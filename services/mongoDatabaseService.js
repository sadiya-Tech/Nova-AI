/**
 * Nova AI — MongoDB Atlas Persistent Database Adapter
 *
 * Security & Architecture:
 * - Reads MONGODB_URI and optional MONGODB_DB_NAME strictly server-side from process.env.
 * - Never exposes connection URIs, passwords, or raw driver stack traces in logs or responses.
 * - Validates all entity IDs and primitive string types to block query-operator injection.
 * - Mirrors the exact conversationStore interface used by server.js.
 */

import crypto from 'node:crypto';
import { MongoClient } from 'mongodb';
import { redactSecrets } from './geminiService.js';

export const DEFAULT_MONGO_DB_NAME = 'nova_ai';
const DEFAULT_OWNER_ID = 'default';
const MAX_TITLE_LENGTH = 80;
const MAX_LIST_LIMIT = 100;

const PLACEHOLDER_URI_PATTERNS = [
  /<db_password>/i,
  /<password>/i,
  /your_actual_mongodb_uri/i,
  /MY_MONGODB_URI/i,
];

export class MongoDatabaseError extends Error {
  constructor(message, { status = 500, code = 'DATABASE_ERROR' } = {}) {
    super(message);
    this.name = 'DatabaseServiceError';
    this.status = status;
    this.code = code;
  }
}

function isValidId(value) {
  return typeof value === 'string' && value.length > 0 && value.length <= 128 && /^[a-zA-Z0-9_-]+$/.test(value);
}

function buildTitle(text) {
  const singleLine = String(text || '').replace(/\s+/g, ' ').trim();
  if (!singleLine) return 'New chat';
  if (singleLine.length <= 32) return singleLine;
  return singleLine.slice(0, 32).trimEnd() + '…';
}

function makeId(prefix) {
  return `${prefix}_${crypto.randomUUID()}`;
}

export function resolveMongoUri(customUri) {
  const raw = String(customUri !== undefined ? customUri : process.env.MONGODB_URI || '').trim();
  if (!raw) return null;
  if (PLACEHOLDER_URI_PATTERNS.some((pattern) => pattern.test(raw))) {
    return null;
  }
  if (!/^mongodb(\+srv)?:\/\//i.test(raw)) {
    return null;
  }
  return raw;
}

export function isMongoConfigured() {
  return Boolean(resolveMongoUri());
}

function extractDbNameFromUri(uri, customDbName) {
  const explicit = String(customDbName !== undefined ? customDbName : process.env.MONGODB_DB_NAME || '').trim();
  if (explicit) return explicit;

  try {
    const asHttp = new URL(uri.replace(/^mongodb(\+srv)?:\/\//i, 'http://'));
    const pathDb = decodeURIComponent(asHttp.pathname.replace(/^\/+/, '').split('/')[0] || '').trim();
    if (pathDb) return pathDb;
  } catch {
    // Fall back to default database name when URI omits a path
  }
  return DEFAULT_MONGO_DB_NAME;
}

function mapConversationDoc(doc, messageCount = 0) {
  return {
    id: doc._id,
    title: doc.title,
    titleLocked: Boolean(doc.titleLocked),
    createdAt: doc.createdAt,
    updatedAt: doc.updatedAt,
    messageCount: Number(messageCount ?? 0),
  };
}

function mapMessageDoc(doc) {
  return {
    id: doc._id,
    conversationId: doc.conversationId,
    role: doc.role,
    content: doc.content,
    timestamp: doc.createdAt,
    isError: false,
  };
}

export function createMongoConversationStore({ uri, dbName, client: injectedClient, ErrorClass = MongoDatabaseError } = {}) {
  let client = injectedClient || null;
  let dbPromise = null;
  let indexesReady = false;

  function makeErr(message, opts) {
    return new ErrorClass(message, opts);
  }

  async function getCollections() {
    if (dbPromise) {
      return dbPromise;
    }

    dbPromise = (async () => {
      const resolvedUri = injectedClient ? 'injected' : resolveMongoUri(uri);
      if (!resolvedUri) {
        throw makeErr('MongoDB connection string is not configured.', {
          status: 503,
          code: 'DATABASE_UNAVAILABLE',
        });
      }

      if (!client) {
        const nextClient = new MongoClient(resolvedUri, {
          serverSelectionTimeoutMS: 5000,
          connectTimeoutMS: 5000,
          socketTimeoutMS: 10000,
          maxPoolSize: 10,
          family: 4,
          autoSelectFamily: false,
        });
        try {
          await nextClient.connect();
          client = nextClient;
        } catch (connectErr) {
          try {
            await nextClient.close();
          } catch {
            // Ignore cleanup failure for failed client
          }
          throw connectErr;
        }
      }

      const resolvedDbName = injectedClient
        ? String(dbName || DEFAULT_MONGO_DB_NAME)
        : extractDbNameFromUri(resolvedUri, dbName);
      const db = client.db(resolvedDbName);
      const conversations = db.collection('conversations');
      const messages = db.collection('messages');

      if (!indexesReady) {
        await conversations.createIndex({ ownerId: 1, updatedAt: -1 });
        await messages.createIndex({ conversationId: 1, seq: 1, createdAt: 1 });
        indexesReady = true;
      }

      return { db, conversations, messages };
    })().catch(async (err) => {
      dbPromise = null;
      indexesReady = false;
      if (client && !injectedClient) {
        const staleClient = client;
        client = null;
        try {
          await staleClient.close();
        } catch {
          // Ignore close error on failed connection
        }
      }
      if (err instanceof ErrorClass || err?.name === 'DatabaseServiceError') {
        throw err;
      }
      const rawMsg = redactSecrets(err?.message || err?.code || 'MONGO_CONNECT_FAILED', resolvedSecret(uri));
      if (/tlsv1 alert internal error|ssl alert number 80/i.test(rawMsg)) {
        console.error(
          '[Database Init Error] MongoDB Atlas rejected the TLS handshake (SSL alert 80). Add 0.0.0.0/0 to MongoDB Atlas > Network Access.'
        );
      } else if (/authentication failed|bad auth/i.test(rawMsg)) {
        console.error(
          '[Database Init Error] MongoDB Atlas authentication failed. Check MONGODB_URI username/password in Settings > Secrets (remove < > brackets).'
        );
      } else {
        console.error('[Database Init Error]', rawMsg);
      }
      throw makeErr('Database is currently unavailable.', {
        status: 503,
        code: 'DATABASE_UNAVAILABLE',
      });
    });

    return dbPromise;
  }

  function resolvedSecret(customUri) {
    return String(customUri !== undefined ? customUri : process.env.MONGODB_URI || '').trim();
  }

  async function isReady() {
    try {
      const { db } = await getCollections();
      await db.command({ ping: 1 });
      return true;
    } catch {
      return false;
    }
  }

  async function listConversations({ ownerId = DEFAULT_OWNER_ID, limit = 50 } = {}) {
    const safeOwner = String(ownerId);
    const safeLimit = Math.max(1, Math.min(Number(limit) || 50, MAX_LIST_LIMIT));
    const { conversations, messages } = await getCollections();

    try {
      const docs = await conversations
        .find({ ownerId: safeOwner })
        .sort({ updatedAt: -1 })
        .limit(safeLimit)
        .toArray();

      if (docs.length === 0) return [];

      const convIds = docs.map((d) => d._id);
      const counts = await messages
        .aggregate([
          { $match: { conversationId: { $in: convIds }, ownerId: safeOwner } },
          { $group: { _id: '$conversationId', count: { $sum: 1 } } },
        ])
        .toArray();
      const countMap = new Map(counts.map((c) => [c._id, Number(c.count || 0)]));

      return docs.map((doc) => mapConversationDoc(doc, countMap.get(doc._id) || 0));
    } catch (err) {
      if (err?.name === 'DatabaseServiceError') throw err;
      console.error('[Database Error] listConversations:', redactSecrets(err?.code || err?.message, resolvedSecret(uri)));
      throw makeErr('Failed to load conversations.', {
        status: 500,
        code: 'DATABASE_READ_ERROR',
      });
    }
  }

  async function createConversation({
    id,
    title = 'New chat',
    titleLocked = false,
    ownerId = DEFAULT_OWNER_ID,
  } = {}) {
    const safeOwner = String(ownerId);
    const conversationId = id ? String(id).trim() : makeId('conv');

    if (!isValidId(conversationId)) {
      throw makeErr('Invalid conversation identifier.', {
        status: 400,
        code: 'INVALID_CONVERSATION_ID',
      });
    }

    const cleanTitle = String(title || 'New chat').replace(/\s+/g, ' ').trim().slice(0, MAX_TITLE_LENGTH) || 'New chat';
    const now = new Date().toISOString();
    const { conversations } = await getCollections();

    try {
      await conversations.insertOne({
        _id: conversationId,
        ownerId: safeOwner,
        title: cleanTitle,
        titleLocked: Boolean(titleLocked),
        createdAt: now,
        updatedAt: now,
        nextSeq: 0,
      });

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
      if (err?.code === 11000) {
        throw makeErr('A conversation with this ID already exists.', {
          status: 409,
          code: 'DUPLICATE_CONVERSATION',
        });
      }
      if (err?.name === 'DatabaseServiceError') throw err;
      console.error('[Database Error] createConversation:', redactSecrets(err?.code || err?.message, resolvedSecret(uri)));
      throw makeErr('Failed to create conversation.', {
        status: 500,
        code: 'DATABASE_WRITE_ERROR',
      });
    }
  }

  async function getConversation(conversationId, { ownerId = DEFAULT_OWNER_ID } = {}) {
    const safeOwner = String(ownerId);
    if (!isValidId(conversationId)) {
      throw makeErr('Invalid conversation identifier.', {
        status: 400,
        code: 'INVALID_CONVERSATION_ID',
      });
    }

    const { conversations, messages } = await getCollections();

    try {
      const doc = await conversations.findOne({ _id: conversationId, ownerId: safeOwner });
      if (!doc) return null;

      const msgDocs = await messages
        .find({ conversationId, ownerId: safeOwner })
        .sort({ seq: 1, createdAt: 1 })
        .toArray();

      return {
        ...mapConversationDoc(doc, msgDocs.length),
        messages: msgDocs.map(mapMessageDoc),
      };
    } catch (err) {
      if (err?.name === 'DatabaseServiceError') throw err;
      console.error('[Database Error] getConversation:', redactSecrets(err?.code || err?.message, resolvedSecret(uri)));
      throw makeErr('Failed to retrieve conversation.', {
        status: 500,
        code: 'DATABASE_READ_ERROR',
      });
    }
  }

  async function findCompletedTurn(conversationId, userMessageId, { ownerId = DEFAULT_OWNER_ID } = {}) {
    if (!isValidId(conversationId) || !isValidId(userMessageId)) {
      return null;
    }
    const saved = await getConversation(conversationId, { ownerId });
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

  async function saveTurn({
    conversationId,
    userMessageId,
    assistantMessageId,
    userContent,
    assistantContent,
    ownerId = DEFAULT_OWNER_ID,
  }) {
    const safeOwner = String(ownerId);
    const convId = conversationId ? String(conversationId).trim() : makeId('conv');

    if (!isValidId(convId)) {
      throw makeErr('Invalid conversation identifier.', {
        status: 400,
        code: 'INVALID_CONVERSATION_ID',
      });
    }

    const uId = userMessageId && isValidId(userMessageId) ? userMessageId : makeId('msg');
    const aId = assistantMessageId && isValidId(assistantMessageId) ? assistantMessageId : makeId('msg');
    const safeUserContent = String(userContent || '');
    const safeAssistantContent = String(assistantContent || '');
    const now = new Date().toISOString();
    const generatedTitle = buildTitle(safeUserContent);

    const { conversations, messages } = await getCollections();

    try {
      const existingConv = await conversations.findOne({ _id: convId });
      if (existingConv && existingConv.ownerId !== safeOwner) {
        throw makeErr('Conversation not found.', {
          status: 404,
          code: 'CONVERSATION_NOT_FOUND',
        });
      }

      const existingUserMsg = await messages.findOne({ _id: uId });
      if (existingUserMsg && existingUserMsg.conversationId !== convId) {
        throw makeErr('Message identifier conflicts with an existing record.', {
          status: 409,
          code: 'MESSAGE_ID_CONFLICT',
        });
      }

      if (existingUserMsg) {
        const existingReply = await messages.findOne(
          {
            conversationId: convId,
            ownerId: safeOwner,
            role: 'assistant',
            seq: { $gt: existingUserMsg.seq },
          },
          { sort: { seq: 1 } }
        );
        if (existingReply) {
          const savedConversation = await getConversation(convId, { ownerId: safeOwner });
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
            assistantMessage: savedConversation.messages.find((m) => m.id === existingReply._id) || null,
          };
        }
      }

      const existingAssistantMsg = await messages.findOne({ _id: aId });
      if (existingAssistantMsg && existingAssistantMsg.conversationId !== convId) {
        throw makeErr('Message identifier conflicts with an existing record.', {
          status: 409,
          code: 'MESSAGE_ID_CONFLICT',
        });
      }

      let baseSeq = 0;
      if (!existingConv) {
        try {
          await conversations.insertOne({
            _id: convId,
            ownerId: safeOwner,
            title: generatedTitle,
            titleLocked: true,
            createdAt: now,
            updatedAt: now,
            nextSeq: 2,
          });
          baseSeq = 0;
        } catch (insertErr) {
          if (insertErr?.code !== 11000) throw insertErr;
          const updated = await conversations.findOneAndUpdate(
            { _id: convId, ownerId: safeOwner },
            { $set: { updatedAt: now }, $inc: { nextSeq: 2 } },
            { returnDocument: 'after' }
          );
          if (!updated) {
            throw makeErr('Conversation not found.', { status: 404, code: 'CONVERSATION_NOT_FOUND' });
          }
          baseSeq = Math.max(0, Number(updated.nextSeq || 2) - 2);
        }
      } else {
        const setFields = existingConv.titleLocked
          ? { updatedAt: now }
          : { title: generatedTitle, titleLocked: true, updatedAt: now };
        const updated = await conversations.findOneAndUpdate(
          { _id: convId, ownerId: safeOwner },
          { $set: setFields, $inc: { nextSeq: 2 } },
          { returnDocument: 'after' }
        );
        baseSeq = Math.max(0, Number(updated?.nextSeq || 2) - 2);
      }

      let nextSeq = baseSeq;
      if (!existingUserMsg) {
        nextSeq += 1;
        await messages.updateOne(
          { _id: uId },
          {
            $setOnInsert: {
              _id: uId,
              conversationId: convId,
              ownerId: safeOwner,
              role: 'user',
              content: safeUserContent,
              createdAt: now,
              seq: nextSeq,
            },
          },
          { upsert: true }
        );
      }

      if (!existingAssistantMsg) {
        nextSeq += 1;
        await messages.updateOne(
          { _id: aId },
          {
            $setOnInsert: {
              _id: aId,
              conversationId: convId,
              ownerId: safeOwner,
              role: 'assistant',
              content: safeAssistantContent,
              createdAt: now,
              seq: nextSeq,
            },
          },
          { upsert: true }
        );
      }

      const savedConversation = await getConversation(convId, { ownerId: safeOwner });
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
        assistantMessage: savedConversation.messages.find((m) => m.id === aId) || null,
      };
    } catch (err) {
      if (err?.name === 'DatabaseServiceError') throw err;
      console.error('[Database Error] saveTurn:', redactSecrets(err?.code || err?.message, resolvedSecret(uri)));
      throw makeErr('Failed to save conversation messages.', {
        status: 500,
        code: 'DATABASE_WRITE_ERROR',
      });
    }
  }

  async function deleteConversation(conversationId, { ownerId = DEFAULT_OWNER_ID } = {}) {
    const safeOwner = String(ownerId);
    if (!isValidId(conversationId)) {
      throw makeErr('Invalid conversation identifier.', {
        status: 400,
        code: 'INVALID_CONVERSATION_ID',
      });
    }

    const { conversations, messages } = await getCollections();

    try {
      const result = await conversations.deleteOne({ _id: conversationId, ownerId: safeOwner });
      if (Number(result?.deletedCount || 0) > 0) {
        await messages.deleteMany({ conversationId, ownerId: safeOwner });
        return true;
      }
      return false;
    } catch (err) {
      if (err?.name === 'DatabaseServiceError') throw err;
      console.error('[Database Error] deleteConversation:', redactSecrets(err?.code || err?.message, resolvedSecret(uri)));
      throw makeErr('Failed to delete conversation.', {
        status: 500,
        code: 'DATABASE_DELETE_ERROR',
      });
    }
  }

  async function close() {
    dbPromise = null;
    indexesReady = false;
    if (client && !injectedClient && typeof client.close === 'function') {
      await client.close();
      client = null;
    }
  }

  return {
    type: 'mongodb',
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
