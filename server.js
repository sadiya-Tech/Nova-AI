/**
 * Nova AI — Stage 10 Hardened Full-Stack Server (Express + Gemini + SQLite Persistence)
 *
 * Security & Architecture:
 * - Frontend lives in /frontend (built to /dist); backend lives in server.js + services/.
 * - GEMINI_API_KEY, GEMINI_MODEL, and DATABASE_PATH are read strictly server-side from process.env.
 * - CORS and cross-origin writes are restricted to an explicit allowlist and same-origin host checks.
 * - Per-IP rate limiting and strict 100kb JSON body limits protect AI and storage endpoints.
 * - Conversations and messages persist in SQLite (node:sqlite) with parameterized queries.
 * - In dev mode (`node server.js --dev`), Vite middleware serves /frontend on port 3000.
 */

import 'dotenv/config';
import express from 'express';
import path from 'node:path';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import {
  MAX_PROMPT_LENGTH,
  MAX_HISTORY_MESSAGES,
  GeminiServiceError,
  createGeminiClient,
  generateGeminiReply,
  getConfiguredModel,
  isGeminiConfigured,
  redactSecrets,
  validateConversationHistory,
} from './services/geminiService.js';
import {
  DatabaseServiceError,
  createConversationStore,
  isValidEntityId,
} from './services/databaseService.js';
import { createPineconeMemoryStore } from './services/pineconeService.js';

export { createGeminiClient, createConversationStore, createPineconeMemoryStore };

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const DEFAULT_PORT = 3000;
const DEFAULT_FRONTEND_ORIGIN = 'http://localhost:3000';
const NOVA_SYSTEM_INSTRUCTION =
  'You are Nova AI, a helpful, clear, and concise personal assistant. Use plain readable text formatting and preserve clear paragraph breaks. Avoid raw HTML.';

function getAllowedOrigins() {
  const rawOrigins = [
    process.env.FRONTEND_ORIGIN,
    process.env.APP_URL,
    DEFAULT_FRONTEND_ORIGIN,
  ]
    .filter(Boolean)
    .flatMap((entry) => String(entry).split(','))
    .map((origin) => origin.trim().replace(/\/+$/, ''))
    .filter(Boolean);

  return new Set(rawOrigins);
}

function isSameOriginHost(requestOrigin, req) {
  try {
    const parsedOrigin = new URL(requestOrigin);
    const forwardedHost = String(req.headers['x-forwarded-host'] || '')
      .split(',')[0]
      .trim();
    const requestHost = forwardedHost || String(req.headers.host || '').trim();
    if (!requestHost) return false;
    return parsedOrigin.host.toLowerCase() === requestHost.toLowerCase();
  } catch {
    return false;
  }
}

function createRateLimiter({ windowMs, max, message }) {
  const buckets = new Map();
  const cleanup = setInterval(() => {
    const now = Date.now();
    for (const [key, entry] of buckets.entries()) {
      if (now >= entry.resetAt) {
        buckets.delete(key);
      }
    }
  }, windowMs);
  if (typeof cleanup.unref === 'function') {
    cleanup.unref();
  }

  return function rateLimitMiddleware(req, res, next) {
    const clientIp = String(req.ip || req.socket?.remoteAddress || 'unknown');
    const now = Date.now();
    let entry = buckets.get(clientIp);
    if (!entry || now >= entry.resetAt) {
      entry = { count: 0, resetAt: now + windowMs };
      buckets.set(clientIp, entry);
    }

    entry.count += 1;
    if (entry.count > max) {
      const retryAfterSeconds = Math.max(1, Math.ceil((entry.resetAt - now) / 1000));
      res.setHeader('Retry-After', String(retryAfterSeconds));
      return res.status(429).json({
        success: false,
        code: 'RATE_LIMITED',
        error: message,
      });
    }

    return next();
  };
}

function sendServiceError(res, err) {
  if (err instanceof GeminiServiceError) {
    console.error(`[Gemini Error] ${err.code}: ${redactSecrets(err.message)}`);
    return res.status(err.status).json({
      success: false,
      code: err.code,
      error: err.message,
    });
  }

  if (err instanceof DatabaseServiceError) {
    console.error(`[Database Error] ${err.code}: ${redactSecrets(err.message)}`);
    return res.status(err.status).json({
      success: false,
      code: err.code,
      error: err.message,
    });
  }

  console.error('[API Error]', redactSecrets(err?.message || 'Unexpected error'));
  return res.status(502).json({
    success: false,
    code: 'SERVER_ERROR',
    error: 'Unable to complete the request. Please try again.',
  });
}

function trimSavedHistory(messages, maxMessages = 20, maxChars = 14000) {
  const selected = [];
  let total = 0;

  for (let i = messages.length - 1; i >= 0; i -= 1) {
    if (selected.length >= Math.min(maxMessages, MAX_HISTORY_MESSAGES)) break;
    const item = messages[i];
    if (item.role !== 'user' && item.role !== 'assistant') continue;
    const content = String(item.content || '').trim();
    if (!content) continue;
    if (total + content.length > maxChars) break;
    selected.push({ role: item.role, content });
    total += content.length;
  }

  return selected.reverse();
}

/**
 * Build and configure the Express application.
 * Accepts optional `{ geminiClient, store, vectorStore, rateLimits }` for deterministic testing.
 */
export function createApp({ geminiClient, store, vectorStore, rateLimits = {} } = {}) {
  const app = express();
  const allowedOrigins = getAllowedOrigins();
  const conversationStore = store || createConversationStore();
  const pineconeStore = vectorStore || createPineconeMemoryStore({ geminiClient });

  const apiRateLimiter = createRateLimiter({
    windowMs: rateLimits.windowMs ?? 60_000,
    max: rateLimits.apiMax ?? 120,
    message: 'Too many requests. Please wait a moment and try again.',
  });
  const aiRateLimiter = createRateLimiter({
    windowMs: rateLimits.windowMs ?? 60_000,
    max: rateLimits.aiMax ?? 20,
    message: 'Rate limit reached. Please wait a moment before sending another message.',
  });

  app.disable('x-powered-by');
  app.set('trust proxy', 1);

  // Baseline security headers (omits X-Frame-Options / frame-ancestors so iframe previews work)
  app.use((_req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
    res.setHeader('Permissions-Policy', 'camera=(), microphone=(), geolocation=()');
    res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
    res.setHeader(
      'Content-Security-Policy',
      "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'"
    );
    next();
  });

  // Strict allowlist + same-origin CORS & cross-origin write guard for API endpoints
  app.use('/api', (req, res, next) => {
    const requestOrigin = req.headers.origin;
    if (requestOrigin) {
      const normalizedOrigin = requestOrigin.replace(/\/+$/, '');
      const allowed = allowedOrigins.has(normalizedOrigin) || isSameOriginHost(normalizedOrigin, req);
      res.setHeader('Vary', 'Origin');

      if (!allowed) {
        if (req.method === 'OPTIONS' || req.method === 'POST' || req.method === 'DELETE' || req.method === 'PUT' || req.method === 'PATCH') {
          return res.status(403).json({
            success: false,
            code: 'FORBIDDEN_ORIGIN',
            error: 'Origin not allowed.',
          });
        }
        return next();
      }

      res.setHeader('Access-Control-Allow-Origin', normalizedOrigin);
      res.setHeader('Access-Control-Allow-Methods', 'GET, POST, DELETE, OPTIONS');
      res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
    }

    if (req.method === 'OPTIONS') {
      return res.sendStatus(204);
    }
    return next();
  });

  app.use('/api', apiRateLimiter);
  app.use(express.json({ limit: '100kb' }));

  // Handle malformed JSON and oversized payloads cleanly for all API callers
  app.use('/api', (err, _req, res, next) => {
    if (!err) return next();
    if (err.type === 'entity.parse.failed') {
      return res.status(400).json({
        success: false,
        code: 'INVALID_JSON',
        error: 'Invalid JSON request body.',
      });
    }
    if (err.type === 'entity.too.large') {
      return res.status(413).json({
        success: false,
        code: 'PAYLOAD_TOO_LARGE',
        error: 'Request payload is too large.',
      });
    }
    return next(err);
  });

  // Lightweight request log (method, path, status only — never logs bodies, messages, or keys)
  app.use('/api', (req, res, next) => {
    res.on('finish', () => {
      console.log(`[API] ${req.method} ${req.originalUrl} -> ${res.statusCode}`);
    });
    next();
  });

  // Health check endpoint (never exposes secrets or DB paths/URIs)
  app.get('/api/health', async (_req, res) => {
    const [databaseReady, vectorStoreReady] = await Promise.all([
      conversationStore.isReady(),
      typeof pineconeStore.isReady === 'function' ? pineconeStore.isReady() : false,
    ]);
    res.json({
      status: 'ok',
      service: 'nova-ai-backend',
      stage: 10,
      geminiConfigured: isGeminiConfigured(),
      databaseReady,
      storage: conversationStore.type || 'sqlite',
      pineconeConfigured:
        typeof pineconeStore.isConfigured === 'function'
          ? Boolean(pineconeStore.isConfigured())
          : false,
      vectorStoreReady: Boolean(vectorStoreReady),
      model: getConfiguredModel(),
    });
  });

  // Stage 8: List saved conversations (newest updated first)
  app.get('/api/conversations', async (req, res) => {
    let limit = 50;
    if (req.query.limit !== undefined) {
      const parsed = Number(req.query.limit);
      if (!Number.isInteger(parsed) || parsed < 1 || parsed > 100) {
        return res.status(400).json({
          success: false,
          code: 'INVALID_LIMIT',
          error: 'Query parameter "limit" must be an integer between 1 and 100.',
        });
      }
      limit = parsed;
    }

    try {
      const conversations = await conversationStore.listConversations({ limit });
      return res.status(200).json({
        success: true,
        conversations,
      });
    } catch (err) {
      return sendServiceError(res, err);
    }
  });

  // Stage 8: Create a conversation
  app.post('/api/conversations', async (req, res) => {
    if (req.body !== undefined && (typeof req.body !== 'object' || req.body === null || Array.isArray(req.body))) {
      return res.status(400).json({
        success: false,
        code: 'INVALID_REQUEST',
        error: 'Request body must be a JSON object.',
      });
    }

    const { id, title } = req.body || {};
    if (id !== undefined && id !== null && !isValidEntityId(id)) {
      return res.status(400).json({
        success: false,
        code: 'INVALID_CONVERSATION_ID',
        error: 'Invalid conversation identifier.',
      });
    }

    if (title !== undefined && title !== null && typeof title !== 'string') {
      return res.status(400).json({
        success: false,
        code: 'INVALID_TITLE',
        error: 'Conversation title must be a string.',
      });
    }

    try {
      const conversation = await conversationStore.createConversation({
        id: id || undefined,
        title: title ? title.trim() : 'New chat',
        titleLocked: Boolean(title && title.trim() && title.trim().toLowerCase() !== 'new chat'),
      });
      return res.status(201).json({
        success: true,
        conversation,
      });
    } catch (err) {
      return sendServiceError(res, err);
    }
  });

  // Stage 8: Retrieve a single conversation and its ordered messages
  app.get('/api/conversations/:id', async (req, res) => {
    const conversationId = req.params.id;
    if (!isValidEntityId(conversationId)) {
      return res.status(400).json({
        success: false,
        code: 'INVALID_CONVERSATION_ID',
        error: 'Invalid conversation identifier.',
      });
    }

    try {
      const conversation = await conversationStore.getConversation(conversationId);
      if (!conversation) {
        return res.status(404).json({
          success: false,
          code: 'CONVERSATION_NOT_FOUND',
          error: 'Conversation not found.',
        });
      }
      return res.status(200).json({
        success: true,
        conversation,
      });
    } catch (err) {
      return sendServiceError(res, err);
    }
  });

  // Stage 8: Delete a conversation and its cascaded messages
  app.delete('/api/conversations/:id', async (req, res) => {
    const conversationId = req.params.id;
    if (!isValidEntityId(conversationId)) {
      return res.status(400).json({
        success: false,
        code: 'INVALID_CONVERSATION_ID',
        error: 'Invalid conversation identifier.',
      });
    }

    try {
      const deleted = await conversationStore.deleteConversation(conversationId);
      if (!deleted) {
        return res.status(404).json({
          success: false,
          code: 'CONVERSATION_NOT_FOUND',
          error: 'Conversation not found.',
        });
      }
      if (typeof pineconeStore.deleteConversationMemories === 'function') {
        try {
          await pineconeStore.deleteConversationMemories(conversationId);
        } catch {
          // Best-effort vector cleanup; primary conversation delete succeeded
        }
      }
      return res.status(200).json({
        success: true,
        deletedId: conversationId,
      });
    } catch (err) {
      return sendServiceError(res, err);
    }
  });

  // Stage 8: Main chat endpoint with multi-turn context + atomic SQLite persistence
  app.post('/api/chat', aiRateLimiter, async (req, res) => {
    if (!req.body || typeof req.body !== 'object' || Array.isArray(req.body)) {
      return res.status(400).json({
        success: false,
        code: 'INVALID_REQUEST',
        error: 'Request body must be a JSON object containing a "message" string.',
      });
    }

    let conversationId = null;
    if (req.body.conversationId !== undefined && req.body.conversationId !== null) {
      if (!isValidEntityId(req.body.conversationId)) {
        return res.status(400).json({
          success: false,
          code: 'INVALID_CONVERSATION_ID',
          error: 'Invalid conversation identifier.',
        });
      }
      conversationId = req.body.conversationId;
    }

    const userMessageId =
      req.body.userMessageId !== undefined && req.body.userMessageId !== null
        ? req.body.userMessageId
        : undefined;
    if (userMessageId !== undefined && !isValidEntityId(userMessageId)) {
      return res.status(400).json({
        success: false,
        code: 'INVALID_MESSAGE_ID',
        error: 'Invalid message identifier.',
      });
    }

    if (typeof req.body.message !== 'string') {
      return res.status(400).json({
        success: false,
        code: 'INVALID_MESSAGE',
        error: 'A string "message" field is required.',
      });
    }

    const message = req.body.message.trim();
    if (!message) {
      return res.status(400).json({
        success: false,
        code: 'EMPTY_MESSAGE',
        error: 'Please enter a message before sending.',
      });
    }

    if (message.length > MAX_PROMPT_LENGTH) {
      return res.status(400).json({
        success: false,
        code: 'MESSAGE_TOO_LONG',
        error: `Message must be ${MAX_PROMPT_LENGTH} characters or fewer.`,
      });
    }

    try {
      // Idempotency guard: if a retry arrives after the turn already committed, return it cleanly
      if (
        conversationId &&
        userMessageId &&
        typeof conversationStore.findCompletedTurn === 'function'
      ) {
        const completed = await conversationStore.findCompletedTurn(conversationId, userMessageId);
        if (completed) {
          return res.status(200).json({
            success: true,
            conversationId: completed.conversation.id,
            model: getConfiguredModel(),
            response: completed.assistantMessage.content,
            conversation: completed.conversation,
            userMessage: completed.userMessage,
            assistantMessage: completed.assistantMessage,
          });
        }
      }

      let history = [];
      if (req.body.history !== undefined && req.body.history !== null) {
        history = validateConversationHistory(req.body.history);
      } else if (conversationId) {
        // Load persisted context when caller omits history
        const saved = await conversationStore.getConversation(conversationId);
        if (saved && Array.isArray(saved.messages)) {
          history = trimSavedHistory(saved.messages);
        }
      }

      let effectiveSystemInstruction = NOVA_SYSTEM_INSTRUCTION;
      if (typeof pineconeStore.queryRelevantMemories === 'function') {
        try {
          const recalledMemories = await pineconeStore.queryRelevantMemories({
            queryText: message,
            excludeConversationId: conversationId || undefined,
            topK: 3,
          });
          if (Array.isArray(recalledMemories) && recalledMemories.length > 0) {
            const memoryBlock = recalledMemories
              .map((item, idx) => `${idx + 1}. ${item.text}`)
              .join('\n');
            effectiveSystemInstruction = `${NOVA_SYSTEM_INSTRUCTION}\n\nRelevant context from earlier conversations (use only when directly helpful to the user's request):\n${memoryBlock}`;
          }
        } catch {
          // Best-effort recall; proceed with normal reply if Pinecone query fails
        }
      }

      const configuredModel = getConfiguredModel();
      const thinkingLevel =
        configuredModel === 'gemini-3.5-flash-lite'
          ? 'minimal'
          : configuredModel === 'gemini-helium'
            ? 'low'
            : undefined;

      const result = await generateGeminiReply(message, {
        history,
        client: geminiClient,
        systemInstruction: effectiveSystemInstruction,
        thinkingLevel,
      });

      // Persist ONLY after Gemini returns a valid non-empty response
      const persisted = await conversationStore.saveTurn({
        conversationId,
        userMessageId,
        userContent: message,
        assistantContent: result.text,
      });

      if (typeof pineconeStore.upsertTurnMemory === 'function') {
        try {
          await pineconeStore.upsertTurnMemory({
            conversationId: persisted.conversation.id,
            userMessageId: persisted.userMessage?.id || userMessageId,
            userContent: message,
            assistantContent: result.text,
          });
        } catch {
          // Best-effort vector indexing; primary turn persistence succeeded
        }
      }

      return res.status(200).json({
        success: true,
        conversationId: persisted.conversation.id,
        model: result.model,
        response: result.text,
        conversation: persisted.conversation,
        userMessage: persisted.userMessage,
        assistantMessage: persisted.assistantMessage,
      });
    } catch (err) {
      return sendServiceError(res, err);
    }
  });

  // Stage 5: Gemini API test endpoint preserved
  app.post('/api/gemini/test', aiRateLimiter, async (req, res) => {
    if (!req.body || typeof req.body !== 'object' || Array.isArray(req.body)) {
      return res.status(400).json({
        success: false,
        code: 'INVALID_REQUEST',
        error: 'Request body must be a JSON object containing a "prompt" string.',
      });
    }

    if (typeof req.body.prompt !== 'string') {
      return res.status(400).json({
        success: false,
        code: 'INVALID_PROMPT',
        error: 'A string "prompt" field is required.',
      });
    }

    const prompt = req.body.prompt.trim();
    if (!prompt) {
      return res.status(400).json({
        success: false,
        code: 'EMPTY_PROMPT',
        error: 'Prompt cannot be empty.',
      });
    }

    if (prompt.length > MAX_PROMPT_LENGTH) {
      return res.status(400).json({
        success: false,
        code: 'PROMPT_TOO_LONG',
        error: `Prompt must be ${MAX_PROMPT_LENGTH} characters or fewer.`,
      });
    }

    try {
      const result = await generateGeminiReply(prompt, {
        client: geminiClient,
      });

      return res.status(200).json({
        success: true,
        model: result.model,
        response: result.text,
      });
    } catch (err) {
      return sendServiceError(res, err);
    }
  });

  // Structured 404 handler for unknown API routes
  app.use('/api', (_req, res) => {
    res.status(404).json({
      success: false,
      code: 'NOT_FOUND',
      error: 'API endpoint not found.',
    });
  });

  return app;
}

function attachFrontendAndErrors(app, viteMiddleware) {
  const distDir = path.join(__dirname, 'dist');
  const frontendDir = path.join(__dirname, 'frontend');

  if (viteMiddleware) {
    app.use(viteMiddleware);
  } else if (fs.existsSync(distDir)) {
    app.use(
      express.static(distDir, {
        index: 'index.html',
        dotfiles: 'ignore',
      })
    );
    app.get('*', (req, res, next) => {
      if (req.path.startsWith('/api/')) return next();
      return res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    app.get('/style.css', (_req, res) => res.sendFile(path.join(frontendDir, 'style.css')));
    app.get('/script.js', (_req, res) => res.sendFile(path.join(frontendDir, 'script.js')));
    app.get('*', (req, res, next) => {
      if (req.path.startsWith('/api/')) return next();
      return res.sendFile(path.join(frontendDir, 'index.html'));
    });
  }

  // Centralized error handler (clean JSON errors, no stack trace leaks)
  app.use((err, _req, res, next) => {
    if (res.headersSent) {
      return next(err);
    }
    if (err?.type === 'entity.parse.failed') {
      return res.status(400).json({
        success: false,
        code: 'INVALID_JSON',
        error: 'Invalid JSON request body.',
      });
    }
    if (err?.type === 'entity.too.large') {
      return res.status(413).json({
        success: false,
        code: 'PAYLOAD_TOO_LARGE',
        error: 'Request payload is too large.',
      });
    }
    console.error('[Server Error]', redactSecrets(err?.message || 'Unexpected error'));
    return res.status(500).json({
      success: false,
      code: 'INTERNAL_ERROR',
      error: 'Internal server error.',
    });
  });
}

export function createFullApp(options = {}) {
  const app = createApp(options);
  attachFrontendAndErrors(app, null);
  return app;
}

const isDirectRun =
  process.argv[1] && path.resolve(process.argv[1]) === path.resolve(__filename);

if (isDirectRun) {
  const isDevMode = process.argv.includes('--dev');
  const port = isDevMode ? DEFAULT_PORT : Number(process.env.PORT) || DEFAULT_PORT;
  const app = createApp();

  const start = async () => {
    let viteMiddleware = null;
    if (isDevMode) {
      const { createServer: createViteServer } = await import('vite');
      const vite = await createViteServer({
        configFile: path.resolve(__dirname, 'vite.config.ts'),
        server: { middlewareMode: true },
        appType: 'spa',
      });
      viteMiddleware = vite.middlewares;
    }

    attachFrontendAndErrors(app, viteMiddleware);

    app.listen(port, '0.0.0.0', () => {
      console.log(
        `Nova AI ${isDevMode ? 'dev' : 'production'} server listening on http://localhost:${port}`
      );
    });
  };

  start().catch((err) => {
    console.error('[Startup Error]', redactSecrets(err?.message || 'Failed to start server'));
    process.exit(1);
  });
}
