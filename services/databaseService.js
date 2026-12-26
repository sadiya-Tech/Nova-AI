/**
 * Nova AI — Stage 8 Persistent Database Service (Node.js built-in node:sqlite)
 *
 * Security & Architecture:
 * - Zero external DB credentials or extra npm packages required.
 * - Database file path is configured strictly server-side via process.env.DATABASE_PATH.
 * - Uses parameterized prepared statements exclusively (prevents SQL injection).
 * - Foreign keys with ON DELETE CASCADE preserve conversation-message integrity.
 * - Never logs message content or internal filesystem paths in API responses.
 */

import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { DatabaseSync } from 'node:sqlite';
import {
  createMongoConversationStore,
  isMongoConfigured,
  resolveMongoUri,
} from './mongoDatabaseService.js';

export { isMongoConfigured };

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export const DEFAULT_DB_PATH = path.join(__dirname, '..', 'data', 'nova.db');
export const DEFAULT_OWNER_ID = 'default';
export const MAX_TITLE_LENGTH = 80;
export const MAX_LIST_LIMIT = 100;

export class DatabaseServiceError extends Error {
  constructor(message, { status = 500, code = 'DATABASE_ERROR' } = {}) {
    super(message);
    this.name = 'DatabaseServiceError';
    this.status = status;
    this.code = code;
  }
}

export function isValidEntityId(value) {
  return typeof value === 'string' && value.length > 0 && value.length <= 128 && /^[a-zA-Z0-9_-]+$/.test(value);
}

export function generateConversationTitle(text) {
  const singleLine = String(text || '').replace(/\s+/g, ' ').trim();
  if (!singleLine) return 'New chat';
  if (singleLine.length <= 32) return singleLine;
  return singleLine.slice(0, 32).trimEnd() + '…';
}

function makeId(prefix) {
  return `${prefix}_${crypto.randomUUID()}`;
}

function resolveDatabasePath(customPath) {
  const raw = (customPath !== undefined ? customPath : process.env.DATABASE_PATH || '').trim();
  if (!raw) {
    return DEFAULT_DB_PATH;
  }
  if (raw === ':memory:') {
    return ':memory:';
  }
  return path.isAbsolute(raw) ? raw : path.resolve(process.cwd(), raw);
}

/**
 * Create a persistent repository for conversations and messages.
 * Uses MongoDB Atlas automatically when MONGODB_URI is configured on the server;
 * otherwise falls back to local SQLite (node:sqlite).
 */
export function createConversationStore({ dbPath, mongoUri, mongoDbName } = {}) {
  if (!dbPath && (resolveMongoUri(mongoUri) || isMongoConfigured())) {
    return createMongoConversationStore({
      uri: mongoUri,
      dbName: mongoDbName,
      ErrorClass: DatabaseServiceError,
    });
  }

  let db = null;
  let resolvedPath = null;

  function ensureOpen() {
    if (db) return db;

    try {
      resolvedPath = resolveDatabasePath(dbPath);
      if (resolvedPath !== ':memory:') {
        const dbDir = path.dirname(resolvedPath);
        fs.mkdirSync(dbDir, { recursive: true, mode: 0o700 });
        try {
          fs.chmodSync(dbDir, 0o700);
        } catch {
          // Ignore chmod restrictions on unsupported filesystems
        }
      }

      const instance = new DatabaseSync(resolvedPath);
      if (resolvedPath !== ':memory:') {
        try {
          fs.chmodSync(resolvedPath, 0o600);
        } catch {
          // Ignore chmod restrictions on unsupported filesystems
        }
      }
      instance.exec('PRAGMA foreign_keys = ON;');
      instance.exec('PRAGMA busy_timeout = 5000;');
      if (resolvedPath !== ':memory:') {
        instance.exec('PRAGMA journal_mode = WAL;');
      }

      instance.exec(`
        CREATE TABLE IF NOT EXISTS conversations (
          id TEXT PRIMARY KEY,
          owner_id TEXT NOT NULL DEFAULT 'default',
          title TEXT NOT NULL,
          title_locked INTEGER NOT NULL DEFAULT 0,
          created_at TEXT NOT NULL,
          updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS messages (
          id TEXT PRIMARY KEY,
          conversation_id TEXT NOT NULL,
          role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
          content TEXT NOT NULL,
          created_at TEXT NOT NULL,
          seq INTEGER NOT NULL,
          FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_conversations_owner_updated
          ON conversations(owner_id, updated_at DESC);

        CREATE INDEX IF NOT EXISTS idx_messages_conversation_seq
          ON messages(conversation_id, seq ASC, created_at ASC);
      `);

      db = instance;
      return db;
    } catch (err) {
      console.error('[Database Init Error]', err?.code || 'INIT_FAILED');
      throw new DatabaseServiceError('Database is currently unavailable.', {
        status: 503,
        code: 'DATABASE_UNAVAILABLE',
      });
    }
  }

  function isReady() {
    try {
      const conn = ensureOpen();
      conn.prepare('SELECT 1 AS ok').get();
      return true;
    } catch {
      return false;
    }
  }

  function mapConversationRow(row) {
    return {
      id: row.id,
      title: row.title,
      titleLocked: Boolean(row.title_locked),
      createdAt: row.created_at,
      updatedAt: row.updated_at,
      messageCount: Number(row.message_count ?? 0),
    };
  }

  function mapMessageRow(row) {
    return {
      id: row.id,
      conversationId: row.conversation_id,
      role: row.role,
      content: row.content,
      timestamp: row.created_at,
      isError: false,
    };
  }

  function listConversations({ ownerId = DEFAULT_OWNER_ID, limit = 50 } = {}) {
    const conn = ensureOpen();
    const safeLimit = Math.max(1, Math.min(Number(limit) || 50, MAX_LIST_LIMIT));

    try {
      const rows = conn
        .prepare(`
          SELECT
            c.id,
            c.title,
            c.title_locked,
            c.created_at,
            c.updated_at,
            COUNT(m.id) AS message_count
          FROM conversations c
          LEFT JOIN messages m ON m.conversation_id = c.id
          WHERE c.owner_id = ?
          GROUP BY c.id
          ORDER BY c.updated_at DESC, c.rowid DESC
          LIMIT ?
        `)
        .all(ownerId, safeLimit);

      return rows.map(mapConversationRow);
    } catch (err) {
      console.error('[Database Error] listConversations:', err?.code || err?.message);
      throw new DatabaseServiceError('Failed to load conversations.', {
        status: 500,
        code: 'DATABASE_READ_ERROR',
      });
    }
  }

  function createConversation({
    id,
    title = 'New chat',
    titleLocked = false,
    ownerId = DEFAULT_OWNER_ID,
  } = {}) {
    const conn = ensureOpen();
    const conversationId = id ? String(id).trim() : makeId('conv');

    if (!isValidEntityId(conversationId)) {
      throw new DatabaseServiceError('Invalid conversation identifier.', {
        status: 400,
        code: 'INVALID_CONVERSATION_ID',
      });
    }

    const cleanTitle = String(title || 'New chat').replace(/\s+/g, ' ').trim().slice(0, MAX_TITLE_LENGTH) || 'New chat';
    const now = new Date().toISOString();

    try {
      conn
        .prepare(`
          INSERT INTO conversations (id, owner_id, title, title_locked, created_at, updated_at)
          VALUES (?, ?, ?, ?, ?, ?)
        `)
        .run(conversationId, ownerId, cleanTitle, titleLocked ? 1 : 0, now, now);

      return {
        id: conversationId,
        title: cleanTitle,
        titleLocked: Boolean(titleLocked),
        createdAt: now,
        updatedAt: now,
        messageCount: 0,
        messages: [],
      };
    } catch (err) {
      if (String(err?.message || '').includes('UNIQUE constraint')) {
        throw new DatabaseServiceError('A conversation with this ID already exists.', {
          status: 409,
          code: 'DUPLICATE_CONVERSATION',
        });
      }
      console.error('[Database Error] createConversation:', err?.code || err?.message);
      throw new DatabaseServiceError('Failed to create conversation.', {
        status: 500,
        code: 'DATABASE_WRITE_ERROR',
      });
    }
  }

  function getConversation(conversationId, { ownerId = DEFAULT_OWNER_ID } = {}) {
    const conn = ensureOpen();
    if (!isValidEntityId(conversationId)) {
      throw new DatabaseServiceError('Invalid conversation identifier.', {
        status: 400,
        code: 'INVALID_CONVERSATION_ID',
      });
    }

    try {
      const row = conn
        .prepare(`
          SELECT
            c.id,
            c.title,
            c.title_locked,
            c.created_at,
            c.updated_at,
            (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count
          FROM conversations c
          WHERE c.id = ? AND c.owner_id = ?
        `)
        .get(conversationId, ownerId);

      if (!row) {
        return null;
      }

      const msgRows = conn
        .prepare(`
          SELECT id, conversation_id, role, content, created_at, seq
          FROM messages
          WHERE conversation_id = ?
          ORDER BY seq ASC, created_at ASC
        `)
        .all(conversationId);

      return {
        ...mapConversationRow(row),
        messages: msgRows.map(mapMessageRow),
      };
    } catch (err) {
      console.error('[Database Error] getConversation:', err?.code || err?.message);
      throw new DatabaseServiceError('Failed to retrieve conversation.', {
        status: 500,
        code: 'DATABASE_READ_ERROR',
      });
    }
  }

  /**
   * Atomically ensure conversation exists and insert both user + assistant messages.
   * Uses INSERT OR IGNORE on primary keys so retries never duplicate stored records.
   */
  function saveTurn({
    conversationId,
    userMessageId,
    assistantMessageId,
    userContent,
    assistantContent,
    ownerId = DEFAULT_OWNER_ID,
  }) {
    const conn = ensureOpen();
    const convId = conversationId ? String(conversationId).trim() : makeId('conv');

    if (!isValidEntityId(convId)) {
      throw new DatabaseServiceError('Invalid conversation identifier.', {
        status: 400,
        code: 'INVALID_CONVERSATION_ID',
      });
    }

    const uId = userMessageId && isValidEntityId(userMessageId) ? userMessageId : makeId('msg');
    const aId = assistantMessageId && isValidEntityId(assistantMessageId) ? assistantMessageId : makeId('msg');
    const now = new Date().toISOString();
    const generatedTitle = generateConversationTitle(userContent);

    try {
      conn.exec('BEGIN IMMEDIATE');

      const existing = conn
        .prepare('SELECT id, title, title_locked, created_at, owner_id FROM conversations WHERE id = ?')
        .get(convId);

      if (existing && existing.owner_id !== ownerId) {
        conn.exec('ROLLBACK');
        throw new DatabaseServiceError('Conversation not found.', {
          status: 404,
          code: 'CONVERSATION_NOT_FOUND',
        });
      }

      if (!existing) {
        conn
          .prepare(`
            INSERT INTO conversations (id, owner_id, title, title_locked, created_at, updated_at)
            VALUES (?, ?, ?, 1, ?, ?)
          `)
          .run(convId, ownerId, generatedTitle, now, now);
      } else if (!existing.title_locked) {
        conn
          .prepare(`
            UPDATE conversations
            SET title = ?, title_locked = 1, updated_at = ?
            WHERE id = ? AND owner_id = ?
          `)
          .run(generatedTitle, now, convId, ownerId);
      } else {
        conn
          .prepare('UPDATE conversations SET updated_at = ? WHERE id = ? AND owner_id = ?')
          .run(now, convId, ownerId);
      }

      const maxRow = conn
        .prepare('SELECT COALESCE(MAX(seq), 0) AS max_seq FROM messages WHERE conversation_id = ?')
        .get(convId);
      let nextSeq = Number(maxRow?.max_seq || 0);

      const insertMsg = conn.prepare(`
        INSERT OR IGNORE INTO messages (id, conversation_id, role, content, created_at, seq)
        VALUES (?, ?, ?, ?, ?, ?)
      `);

      const userRow = conn
        .prepare('SELECT conversation_id, seq FROM messages WHERE id = ?')
        .get(uId);
      if (userRow && userRow.conversation_id !== convId) {
        conn.exec('ROLLBACK');
        throw new DatabaseServiceError('Message identifier conflicts with an existing record.', {
          status: 409,
          code: 'MESSAGE_ID_CONFLICT',
        });
      }
      if (userRow) {
        const existingReply = conn
          .prepare(`
            SELECT id, conversation_id, role, content, created_at, seq
            FROM messages
            WHERE conversation_id = ? AND role = 'assistant' AND seq > ?
            ORDER BY seq ASC
            LIMIT 1
          `)
          .get(convId, userRow.seq);
        if (existingReply) {
          conn.exec('ROLLBACK');
          const savedConversation = getConversation(convId, { ownerId });
          return {
            conversation: {
              id: savedConversation.id,
              title: savedConversation.title,
              titleLocked: savedConversation.titleLocked,
              createdAt: savedConversation.createdAt,
              updatedAt: savedConversation.updatedAt,
              messageCount: savedConversation.messageCount,
            },
            userMessage: savedConversation.messages.find((m) => m.id === uId) || null,
            assistantMessage: savedConversation.messages.find((m) => m.id === existingReply.id) || null,
          };
        }
      }
      if (!userRow) {
        nextSeq += 1;
        insertMsg.run(uId, convId, 'user', userContent, now, nextSeq);
      }

      const assistantRow = conn
        .prepare('SELECT conversation_id FROM messages WHERE id = ?')
        .get(aId);
      if (assistantRow && assistantRow.conversation_id !== convId) {
        conn.exec('ROLLBACK');
        throw new DatabaseServiceError('Message identifier conflicts with an existing record.', {
          status: 409,
          code: 'MESSAGE_ID_CONFLICT',
        });
      }
      if (!assistantRow) {
        nextSeq += 1;
        insertMsg.run(aId, convId, 'assistant', assistantContent, now, nextSeq);
      }

      conn.exec('COMMIT');

      const savedConversation = getConversation(convId, { ownerId });
      const userMessage = savedConversation.messages.find((m) => m.id === uId) || null;
      const assistantMessage = savedConversation.messages.find((m) => m.id === aId) || null;

      return {
        conversation: {
          id: savedConversation.id,
          title: savedConversation.title,
          titleLocked: savedConversation.titleLocked,
          createdAt: savedConversation.createdAt,
          updatedAt: savedConversation.updatedAt,
          messageCount: savedConversation.messageCount,
        },
        userMessage,
        assistantMessage,
      };
    } catch (err) {
      try {
        conn.exec('ROLLBACK');
      } catch {
        // Ignore rollback failure when transaction wasn't started
      }
      if (err instanceof DatabaseServiceError) {
        throw err;
      }
      console.error('[Database Error] saveTurn:', err?.code || err?.message);
      throw new DatabaseServiceError('Failed to save conversation messages.', {
        status: 500,
        code: 'DATABASE_WRITE_ERROR',
      });
    }
  }

  function deleteConversation(conversationId, { ownerId = DEFAULT_OWNER_ID } = {}) {
    const conn = ensureOpen();
    if (!isValidEntityId(conversationId)) {
      throw new DatabaseServiceError('Invalid conversation identifier.', {
        status: 400,
        code: 'INVALID_CONVERSATION_ID',
      });
    }

    try {
      const result = conn
        .prepare('DELETE FROM conversations WHERE id = ? AND owner_id = ?')
        .run(conversationId, ownerId);

      return Number(result?.changes || 0) > 0;
    } catch (err) {
      console.error('[Database Error] deleteConversation:', err?.code || err?.message);
      throw new DatabaseServiceError('Failed to delete conversation.', {
        status: 500,
        code: 'DATABASE_DELETE_ERROR',
      });
    }
  }

  function close() {
    if (db) {
      db.close();
      db = null;
    }
  }

  function findCompletedTurn(conversationId, userMessageId, { ownerId = DEFAULT_OWNER_ID } = {}) {
    if (!isValidEntityId(conversationId) || !isValidEntityId(userMessageId)) {
      return null;
    }
    const saved = getConversation(conversationId, { ownerId });
    if (!saved || !Array.isArray(saved.messages)) {
      return null;
    }
    const userIndex = saved.messages.findIndex((m) => m.id === userMessageId && m.role === 'user');
    if (userIndex < 0) return null;
    const nextAssistant = saved.messages.slice(userIndex + 1).find((m) => m.role === 'assistant');
    if (!nextAssistant) return null;
    return {
      conversation: {
        id: saved.id,
        title: saved.title,
        titleLocked: saved.titleLocked,
        createdAt: saved.createdAt,
        updatedAt: saved.updatedAt,
        messageCount: saved.messageCount,
      },
      userMessage: saved.messages[userIndex],
      assistantMessage: nextAssistant,
    };
  }

  return {
    type: 'sqlite',
    isReady,
    listConversations,
    createConversation,
    getConversation,
    findCompletedTurn,
    saveTurn,
    deleteConversation,
    close,
  };
}
