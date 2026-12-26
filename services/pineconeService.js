/**
 * Nova AI — Server-Side Pinecone Vector & Document Memory Service (@pinecone-database/pinecone)
 *
 * Security & Reliability rules:
 * - Reads PINECONE_API_KEY, PINECONE_INDEX, PINECONE_INDEX_HOST, and PINECONE_NAMESPACE strictly from process.env.
 * - Validates hostnames and index names so malformed or swapped env values cannot trigger invalid network calls.
 * - Automatically supports both Pinecone Document Schema indexes (integrated embedding or dense_vector fields)
 *   and classic Vector indexes (paired with Gemini `gemini-embedding-2` matching index dimension).
 * - Never logs or returns API keys or sensitive credentials; degrades gracefully so /api/chat never fails.
 */

import { Pinecone } from '@pinecone-database/pinecone';
import {
  generateTextEmbedding,
  redactSecrets,
} from './geminiService.js';

export const DEFAULT_PINECONE_INDEX = 'nova-ai-memory';
export const DEFAULT_PINECONE_NAMESPACE = 'default';
export const DEFAULT_PINECONE_CLOUD = 'aws';
export const DEFAULT_PINECONE_REGION = 'us-east-1';
export const MAX_MEMORY_TEXT_CHARS = 1200;
export const MAX_SNIPPET_CHARS = 480;
export const DEFAULT_QUERY_TOP_K = 3;
export const DEFAULT_VECTOR_MIN_SCORE = 0.65;
export const DEFAULT_DOCUMENT_MIN_SCORE = 0.25;
const HEALTH_CACHE_TTL_MS = 30_000;
const OP_TIMEOUT_MS = 5_000;

const PLACEHOLDER_KEYS = new Set([
  'YOUR_PINECONE_API_KEY',
  'MY_PINECONE_API_KEY',
  'your_pinecone_api_key',
  'your_actual_pinecone_api_key',
  'PINECONE_API_KEY',
]);

const VALID_HOSTNAME_RE = /^[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?(?::\d{1,5})?$/i;
const VALID_INDEX_NAME_RE = /^[a-z0-9](?:[a-z0-9-]{0,43}[a-z0-9])?$/;

function resolvePineconeApiKey(overrideKey) {
  const raw =
    overrideKey !== undefined ? overrideKey : process.env.PINECONE_API_KEY || '';
  const trimmed = String(raw || '').trim();
  if (!trimmed || PLACEHOLDER_KEYS.has(trimmed)) {
    return null;
  }
  if (/[\s"'()=]/.test(trimmed)) {
    return null;
  }
  return trimmed;
}

export function normalizeValidHost(rawHost) {
  const trimmed = String(rawHost || '').trim();
  if (!trimmed || /[\s"'()=;\r\n]/.test(trimmed)) {
    return null;
  }
  const withoutProto = trimmed.replace(/^https?:\/\//i, '').replace(/\/+$/, '');
  if (!withoutProto || !withoutProto.includes('.') || withoutProto.includes('/')) {
    return null;
  }
  if (!VALID_HOSTNAME_RE.test(withoutProto)) {
    return null;
  }
  return withoutProto;
}

export function isValidIndexName(name) {
  return VALID_INDEX_NAME_RE.test(String(name || '').trim());
}

export function resolvePineconeConfig(overrides = {}) {
  const apiKey = resolvePineconeApiKey(overrides.apiKey);

  const rawIndex =
    overrides.indexName !== undefined
      ? overrides.indexName
      : process.env.PINECONE_INDEX || '';
  const trimmedIndex = String(rawIndex || '').trim();

  const rawHost =
    overrides.indexHost !== undefined
      ? overrides.indexHost
      : process.env.PINECONE_INDEX_HOST || '';
  const trimmedHost = String(rawHost || '').trim();

  let indexHost = normalizeValidHost(trimmedHost);
  const invalidHostProvided = Boolean(trimmedHost) && !indexHost;

  let indexName = DEFAULT_PINECONE_INDEX;
  let explicitIndexName = false;
  let hostFromIndexEnv = null;

  if (trimmedIndex) {
    const maybeHost = normalizeValidHost(trimmedIndex);
    if (maybeHost) {
      hostFromIndexEnv = maybeHost;
      if (!indexHost) {
        indexHost = maybeHost;
      }
    } else if (isValidIndexName(trimmedIndex)) {
      indexName = trimmedIndex;
      explicitIndexName = true;
    }
  }

  const namespace =
    String(
      overrides.namespace !== undefined
        ? overrides.namespace
        : process.env.PINECONE_NAMESPACE || DEFAULT_PINECONE_NAMESPACE
    ).trim() || DEFAULT_PINECONE_NAMESPACE;
  const cloud =
    String(
      overrides.cloud !== undefined
        ? overrides.cloud
        : process.env.PINECONE_CLOUD || DEFAULT_PINECONE_CLOUD
    ).trim() || DEFAULT_PINECONE_CLOUD;
  const region =
    String(
      overrides.region !== undefined
        ? overrides.region
        : process.env.PINECONE_REGION || DEFAULT_PINECONE_REGION
    ).trim() || DEFAULT_PINECONE_REGION;

  return {
    apiKey,
    indexName,
    explicitIndexName,
    indexHost: indexHost || null,
    hostFromIndexEnv,
    invalidHostProvided,
    namespace,
    cloud,
    region,
  };
}

export function isPineconeConfigured(overrides = {}) {
  return Boolean(resolvePineconeConfig(overrides).apiKey);
}

function formatSafeError(err) {
  const raw = redactSecrets(err?.message || 'Pinecone error');
  return raw.replace(/https?:\/\/\S+/gi, '[URL]').slice(0, 260);
}

function withTimeout(promise, ms, label = 'Pinecone operation') {
  let timer;
  return Promise.race([
    promise,
    new Promise((_, reject) => {
      timer = setTimeout(() => {
        const err = new Error(`${label} timed out`);
        err.code = 'ETIMEDOUT';
        reject(err);
      }, ms);
    }),
  ]).finally(() => clearTimeout(timer));
}

function inspectIndexSchema(described) {
  if (!described || typeof described !== 'object') {
    return {
      mode: 'vectors',
      dimension: null,
      embedField: null,
      textField: null,
      denseVectorField: null,
      hasTitleField: false,
    };
  }

  const fields = described.schema?.fields;
  let dimension =
    Number.isInteger(described.dimension) && described.dimension > 0
      ? described.dimension
      : null;
  let embedField = null;
  let textField = null;
  let denseVectorField = null;
  let hasTitleField = false;
  let hasDocumentSchemaFields = false;

  if (fields && typeof fields === 'object') {
    for (const [fieldName, field] of Object.entries(fields)) {
      if (!field || typeof field !== 'object') continue;
      if (fieldName === 'title' && field.type === 'string') {
        hasTitleField = true;
      }
      if (field.type === 'string') {
        if (field.embed) {
          embedField = embedField || fieldName;
          hasDocumentSchemaFields = true;
          if (!dimension && Number.isInteger(field.embed.dimension)) {
            dimension = field.embed.dimension;
          }
        }
        if (field.fullTextSearch && !textField) {
          textField = fieldName;
          hasDocumentSchemaFields = true;
        }
      } else if (field.type === 'dense_vector') {
        if (!dimension && Number.isInteger(field.dimension) && field.dimension > 0) {
          dimension = field.dimension;
        }
        if (fieldName !== '_values') {
          denseVectorField = denseVectorField || fieldName;
          hasDocumentSchemaFields = true;
        }
      }
    }
  }

  // Legacy integrated index (created with createForModel) exposes `embed` at top-level
  if (!embedField && described.embed?.fieldMap?.text) {
    return {
      mode: 'legacy_records',
      dimension,
      embedField: described.embed.fieldMap.text,
      textField: described.embed.fieldMap.text,
      denseVectorField: null,
      hasTitleField: false,
    };
  }

  const mode =
    embedField || textField || denseVectorField || hasDocumentSchemaFields
      ? 'documents'
      : 'vectors';

  return {
    mode,
    dimension,
    embedField,
    textField,
    denseVectorField,
    hasTitleField,
  };
}

function isNotFoundError(err) {
  const status = Number(err?.status || err?.statusCode || 0);
  const msg = String(err?.message || '').toLowerCase();
  return (
    status === 404 ||
    msg.includes('not found') ||
    msg.includes('404') ||
    msg.includes('does not exist')
  );
}

function sanitizeSnippet(text, maxChars = MAX_SNIPPET_CHARS) {
  return String(text || '')
    .replace(/[\u0000-\u001F\u007F]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, maxChars);
}

export function buildTurnMemoryText(userContent, assistantContent) {
  const cleanUser = String(userContent || '').trim().slice(0, 500);
  const cleanAssistant = String(assistantContent || '').trim().slice(0, 650);
  return `User: ${cleanUser}\nAssistant: ${cleanAssistant}`.slice(
    0,
    MAX_MEMORY_TEXT_CHARS
  );
}

/**
 * Create a resilient server-side Pinecone vector/document memory store.
 * Accepts optional `{ client, embedFn, geminiClient, ... }` for deterministic tests.
 */
export function createPineconeMemoryStore(options = {}) {
  const {
    client: injectedClient,
    embedFn: injectedEmbedFn,
    geminiClient,
    autoCreateIndex = true,
  } = options;

  let cachedClient = injectedClient || null;
  let cachedHost = null;
  let cachedSchemaInfo = null;
  let healthCache = { ready: false, checkedAt: 0 };
  let initPromise = null;
  let warnedInvalidHost = false;

  function getConfig() {
    const cfg = resolvePineconeConfig(options);
    if (cfg.invalidHostProvided && !warnedInvalidHost) {
      warnedInvalidHost = true;
      console.warn(
        '[Pinecone Config Warning] Ignored invalid PINECONE_INDEX_HOST value; expected a hostname such as "my-index-xxxxx.svc.region.pinecone.io" or leave blank to resolve by PINECONE_INDEX.'
      );
    }
    return cfg;
  }

  function isConfigured() {
    if (injectedClient) return true;
    return Boolean(getConfig().apiKey);
  }

  function resetConnectionCache() {
    if (!injectedClient) {
      cachedClient = null;
    }
    cachedHost = null;
    cachedSchemaInfo = null;
    healthCache = { ready: false, checkedAt: 0 };
  }

  function getClient() {
    if (injectedClient) return injectedClient;
    const cfg = getConfig();
    if (!cfg.apiKey) return null;
    if (!cachedClient) {
      cachedClient = new Pinecone({ apiKey: cfg.apiKey });
    }
    return cachedClient;
  }

  async function embedText(text, { outputDimensionality } = {}) {
    if (typeof injectedEmbedFn === 'function') {
      const vec = await injectedEmbedFn(text, { outputDimensionality });
      return Array.isArray(vec) ? vec : vec?.values || null;
    }
    const embedded = await generateTextEmbedding(text, {
      client: geminiClient,
      outputDimensionality,
    });
    return embedded.values;
  }

  async function describeConfiguredIndex(pc, indexName) {
    if (pc.indexes && typeof pc.indexes.describe === 'function') {
      return withTimeout(
        pc.indexes.describe(indexName),
        OP_TIMEOUT_MS,
        'Pinecone describe index'
      );
    }
    if (typeof pc.describeIndex === 'function') {
      return withTimeout(
        pc.describeIndex(indexName),
        OP_TIMEOUT_MS,
        'Pinecone describe index'
      );
    }
    return null;
  }

  async function listProjectIndexes(pc) {
    if (pc.indexes && typeof pc.indexes.list === 'function') {
      const res = await withTimeout(
        pc.indexes.list(),
        OP_TIMEOUT_MS,
        'Pinecone list indexes'
      );
      return Array.isArray(res?.indexes) ? res.indexes : [];
    }
    if (typeof pc.listIndexes === 'function') {
      const res = await withTimeout(
        pc.listIndexes(),
        OP_TIMEOUT_MS,
        'Pinecone list indexes'
      );
      return Array.isArray(res?.indexes) ? res.indexes : [];
    }
    return [];
  }

  async function createDenseIndex(pc, cfg, dimension) {
    if (pc.indexes && typeof pc.indexes.create === 'function') {
      return withTimeout(
        pc.indexes.create({
          name: cfg.indexName,
          schema: {
            fields: {
              _values: {
                type: 'dense_vector',
                dimension,
                metric: 'cosine',
              },
            },
          },
          deployment: {
            deploymentType: 'managed',
            cloud: cfg.cloud,
            region: cfg.region,
          },
          waitUntilReady: true,
          suppressConflicts: true,
        }),
        15_000,
        'Pinecone create index'
      );
    }
    return null;
  }

  async function resolveTargetIndex({ allowCreate = false, dimension = null } = {}) {
    if (!isConfigured()) return null;
    const pc = getClient();
    if (!pc) return null;

    const cfg = getConfig();
    const activeHost = cfg.indexHost || cachedHost;

    if (activeHost && cachedSchemaInfo) {
      return {
        index: pc.index({ host: activeHost, namespace: cfg.namespace }),
        ...cachedSchemaInfo,
      };
    }

    if (initPromise) {
      return initPromise;
    }

    initPromise = (async () => {
      try {
        let described = null;

        if (activeHost) {
          // Resolve schema metadata for the host so we know if it uses documents vs vectors API
          try {
            const existing = await listProjectIndexes(pc);
            described =
              existing.find(
                (idx) => normalizeValidHost(idx?.host) === activeHost
              ) || null;
          } catch {
            // Fall back to direct data-plane stats probe if control-plane listing fails
          }

          if (!described) {
            const directIndex = pc.index({
              host: activeHost,
              namespace: cfg.namespace,
            });
            let dim = null;
            if (typeof directIndex.describeIndexStats === 'function') {
              const stats = await withTimeout(
                directIndex.describeIndexStats(),
                OP_TIMEOUT_MS,
                'Pinecone index stats'
              );
              if (Number.isInteger(stats?.dimension) && stats.dimension > 0) {
                dim = stats.dimension;
              }
            }
            cachedHost = activeHost;
            cachedSchemaInfo = {
              mode: 'vectors',
              dimension: dim,
              embedField: null,
              textField: null,
              denseVectorField: null,
              hasTitleField: false,
            };
            healthCache = { ready: true, checkedAt: Date.now() };
            return {
              index: directIndex,
              ...cachedSchemaInfo,
            };
          }
        } else {
          if (cfg.explicitIndexName || allowCreate) {
            try {
              described = await describeConfiguredIndex(pc, cfg.indexName);
            } catch (err) {
              if (!isNotFoundError(err)) {
                throw err;
              }
            }
          }

          if (!described && !cfg.explicitIndexName) {
            const existing = await listProjectIndexes(pc);
            const readyUsable = existing.filter((idx) => {
              const ready =
                idx?.status?.ready === undefined ? true : Boolean(idx.status.ready);
              const info = inspectIndexSchema(idx);
              return ready && (Boolean(info.dimension) || Boolean(info.embedField));
            });
            const byDefaultName = readyUsable.find(
              (idx) => idx.name === cfg.indexName
            );
            if (byDefaultName) {
              described = byDefaultName;
            } else if (readyUsable.length === 1) {
              described = readyUsable[0];
            }
          }

          if (
            !described &&
            allowCreate &&
            autoCreateIndex &&
            Number.isInteger(dimension) &&
            dimension > 0
          ) {
            described = await createDenseIndex(pc, cfg, dimension);
          }
        }

        if (!described) {
          healthCache = { ready: false, checkedAt: Date.now() };
          return null;
        }

        const isIndexReady =
          described.status?.ready === undefined ? true : Boolean(described.status.ready);
        if (!isIndexReady) {
          healthCache = { ready: false, checkedAt: Date.now() };
          return null;
        }

        const resolvedHost =
          (described.host ? normalizeValidHost(described.host) : null) ||
          activeHost;
        if (resolvedHost) {
          cachedHost = resolvedHost;
        }

        const schemaInfo = inspectIndexSchema(described);
        cachedSchemaInfo = schemaInfo;
        healthCache = { ready: true, checkedAt: Date.now() };

        const targetName = described.name || cfg.indexName;
        const indexClient = resolvedHost
          ? pc.index({ host: resolvedHost, namespace: cfg.namespace })
          : pc.index({ name: targetName, namespace: cfg.namespace });

        return {
          index: indexClient,
          ...schemaInfo,
        };
      } catch (err) {
        resetConnectionCache();
        throw err;
      } finally {
        initPromise = null;
      }
    })();

    return initPromise;
  }

  async function isReady() {
    if (!isConfigured()) {
      return false;
    }
    const now = Date.now();
    if (healthCache.ready && now - healthCache.checkedAt < HEALTH_CACHE_TTL_MS) {
      return true;
    }
    try {
      const resolved = await resolveTargetIndex({ allowCreate: false });
      return Boolean(resolved);
    } catch (err) {
      console.warn(`[Pinecone Health Warning] ${formatSafeError(err)}`);
      return false;
    }
  }

  async function upsertTurnMemory({
    conversationId,
    userMessageId,
    userContent,
    assistantContent,
  }) {
    if (!isConfigured()) {
      return { stored: false, reason: 'not_configured' };
    }
    const cleanConversationId = String(conversationId || '').trim();
    const cleanUser = String(userContent || '').trim();
    const cleanAssistant = String(assistantContent || '').trim();
    if (!cleanConversationId || !cleanUser || !cleanAssistant) {
      return { stored: false, reason: 'empty_input' };
    }

    try {
      const memoryText = buildTurnMemoryText(cleanUser, cleanAssistant);
      const safeMessageId = String(userMessageId || Date.now()).trim();
      const recordId = `turn:${cleanConversationId}:${safeMessageId}`;
      const createdAt = new Date().toISOString();

      let target = await resolveTargetIndex({ allowCreate: false });

      // Mode 1: Schema-based Document Index with integrated embedding
      if (target && target.mode === 'documents' && target.embedField) {
        const doc = {
          _id: recordId,
          [target.embedField]: sanitizeSnippet(memoryText, MAX_MEMORY_TEXT_CHARS),
          conversationId: cleanConversationId,
          userMessageId: safeMessageId,
          createdAt,
        };
        if (target.hasTitleField) {
          doc.title = sanitizeSnippet(cleanUser, 120);
        }
        await withTimeout(
          target.index.documents.upsert({ documents: [doc] }),
          OP_TIMEOUT_MS,
          'Pinecone document upsert'
        );
        return { stored: true, id: recordId, mode: 'documents' };
      }

      // Mode 2: Dense vectors (or schema document index with dense_vector field)
      const targetDimension = target?.dimension || null;
      const vector = await embedText(memoryText, {
        outputDimensionality: targetDimension || undefined,
      });
      if (!Array.isArray(vector) || vector.length === 0) {
        return { stored: false, reason: 'empty_embedding' };
      }

      if (!target) {
        target = await resolveTargetIndex({
          allowCreate: true,
          dimension: vector.length,
        });
      }
      if (!target || !target.index) {
        return { stored: false, reason: 'index_unavailable' };
      }

      if (target.dimension && target.dimension !== vector.length) {
        console.warn(
          `[Pinecone Dimension Mismatch] Index expects ${target.dimension} dimensions, embedding produced ${vector.length}.`
        );
        return { stored: false, reason: 'dimension_mismatch' };
      }

      if (target.mode === 'documents' && target.denseVectorField) {
        const doc = {
          _id: recordId,
          [target.denseVectorField]: vector,
          ...(target.textField
            ? { [target.textField]: sanitizeSnippet(memoryText, MAX_MEMORY_TEXT_CHARS) }
            : {}),
          ...(target.hasTitleField ? { title: sanitizeSnippet(cleanUser, 120) } : {}),
          conversationId: cleanConversationId,
          userMessageId: safeMessageId,
          createdAt,
        };
        await withTimeout(
          target.index.documents.upsert({ documents: [doc] }),
          OP_TIMEOUT_MS,
          'Pinecone document upsert'
        );
        return { stored: true, id: recordId, mode: 'documents' };
      }

      await withTimeout(
        target.index.upsert({
          records: [
            {
              id: recordId,
              values: vector,
              metadata: {
                conversationId: cleanConversationId,
                userMessageId: safeMessageId,
                text: sanitizeSnippet(memoryText, MAX_MEMORY_TEXT_CHARS),
                createdAt,
              },
            },
          ],
        }),
        OP_TIMEOUT_MS,
        'Pinecone upsert'
      );

      return { stored: true, id: recordId, mode: 'vectors' };
    } catch (err) {
      console.warn(`[Pinecone Upsert Warning] ${formatSafeError(err)}`);
      return { stored: false, reason: 'error' };
    }
  }

  async function queryRelevantMemories({
    queryText,
    excludeConversationId,
    topK = DEFAULT_QUERY_TOP_K,
    minScore,
  }) {
    if (!isConfigured()) {
      return [];
    }
    const cleanQuery = String(queryText || '').trim();
    if (!cleanQuery) {
      return [];
    }

    try {
      const target = await resolveTargetIndex({ allowCreate: false });
      if (!target || !target.index) {
        return [];
      }

      const threshold =
        typeof minScore === 'number'
          ? minScore
          : target.mode === 'documents'
            ? DEFAULT_DOCUMENT_MIN_SCORE
            : DEFAULT_VECTOR_MIN_SCORE;

      // Mode 1: Schema-based Document Index
      if (target.mode === 'documents' && target.embedField) {
        const includeFields = [target.embedField, 'conversationId', 'createdAt'];
        if (target.hasTitleField) includeFields.push('title');

        const searchOptions = {
          scoreBy: [{ type: 'embed', field: target.embedField, query: cleanQuery }],
          topK: Math.max(1, topK) + 3,
          includeFields,
        };
        if (excludeConversationId) {
          searchOptions.filter = {
            conversationId: { $ne: String(excludeConversationId) },
          };
        }

        const response = await withTimeout(
          target.index.documents.search(searchOptions),
          OP_TIMEOUT_MS,
          'Pinecone document search'
        );

        const matches = Array.isArray(response?.matches) ? response.matches : [];
        const seen = new Set();
        const results = [];

        for (const match of matches) {
          const score = Number(match?._score ?? 0);
          if (!Number.isFinite(score) || score < threshold) continue;
          const convId = String(match?.conversationId || '');
          if (excludeConversationId && convId === String(excludeConversationId)) {
            continue;
          }
          const rawText = match?.[target.embedField] || match?.title || '';
          const snippet = sanitizeSnippet(rawText, MAX_SNIPPET_CHARS);
          if (!snippet || seen.has(snippet)) continue;
          seen.add(snippet);
          results.push({
            id: String(match._id || ''),
            score,
            conversationId: convId,
            text: snippet,
            createdAt: match.createdAt ? String(match.createdAt) : undefined,
          });
          if (results.length >= topK) break;
        }
        return results;
      }

      // Mode 2: Dense Vector Query (via Gemini embedding)
      const vector = await embedText(cleanQuery, {
        outputDimensionality: target.dimension || undefined,
      });
      if (!Array.isArray(vector) || vector.length === 0) {
        return [];
      }

      if (target.dimension && target.dimension !== vector.length) {
        console.warn(
          `[Pinecone Dimension Mismatch] Index expects ${target.dimension} dimensions, query produced ${vector.length}.`
        );
        return [];
      }

      if (target.mode === 'documents' && target.denseVectorField) {
        const includeFields = ['conversationId', 'createdAt'];
        if (target.textField) includeFields.push(target.textField);
        if (target.hasTitleField) includeFields.push('title');

        const response = await withTimeout(
          target.index.documents.search({
            scoreBy: [{ type: 'dense_vector', field: target.denseVectorField, values: vector }],
            ...(excludeConversationId
              ? { filter: { conversationId: { $ne: String(excludeConversationId) } } }
              : {}),
            topK: Math.max(1, topK) + 3,
            includeFields,
          }),
          OP_TIMEOUT_MS,
          'Pinecone document vector search'
        );

        const matches = Array.isArray(response?.matches) ? response.matches : [];
        const seen = new Set();
        const results = [];
        for (const match of matches) {
          const score = Number(match?._score ?? 0);
          if (!Number.isFinite(score) || score < threshold) continue;
          const convId = String(match?.conversationId || '');
          if (excludeConversationId && convId === String(excludeConversationId)) continue;
          const rawText = (target.textField && match?.[target.textField]) || match?.title || '';
          const snippet = sanitizeSnippet(rawText, MAX_SNIPPET_CHARS);
          if (!snippet || seen.has(snippet)) continue;
          seen.add(snippet);
          results.push({
            id: String(match._id || ''),
            score,
            conversationId: convId,
            text: snippet,
            createdAt: match.createdAt ? String(match.createdAt) : undefined,
          });
          if (results.length >= topK) break;
        }
        return results;
      }

      const queryOptions = {
        vector,
        topK: Math.max(1, topK) + 3,
        includeMetadata: true,
      };
      if (excludeConversationId) {
        queryOptions.filter = {
          conversationId: { $ne: String(excludeConversationId) },
        };
      }

      const response = await withTimeout(
        target.index.query(queryOptions),
        OP_TIMEOUT_MS,
        'Pinecone query'
      );

      const matches = Array.isArray(response?.matches) ? response.matches : [];
      const seen = new Set();
      const results = [];

      for (const match of matches) {
        const score = Number(match?.score ?? 0);
        if (!Number.isFinite(score) || score < threshold) continue;
        const meta = match?.metadata || {};
        const convId = String(meta.conversationId || '');
        if (excludeConversationId && convId === String(excludeConversationId)) {
          continue;
        }
        const snippet = sanitizeSnippet(meta.text || '', MAX_SNIPPET_CHARS);
        if (!snippet || seen.has(snippet)) continue;
        seen.add(snippet);
        results.push({
          id: String(match.id || ''),
          score,
          conversationId: convId,
          text: snippet,
          createdAt: meta.createdAt ? String(meta.createdAt) : undefined,
        });
        if (results.length >= topK) break;
      }

      return results;
    } catch (err) {
      console.warn(`[Pinecone Query Warning] ${formatSafeError(err)}`);
      return [];
    }
  }

  async function deleteConversationMemories(conversationId) {
    if (!isConfigured()) {
      return { deleted: false, reason: 'not_configured' };
    }
    const cleanConversationId = String(conversationId || '').trim();
    if (!cleanConversationId) {
      return { deleted: false, reason: 'empty_id' };
    }

    try {
      const target = await resolveTargetIndex({ allowCreate: false });
      if (!target || !target.index) {
        return { deleted: false, reason: 'index_unavailable' };
      }

      const prefix = `turn:${cleanConversationId}:`;

      if (target.mode === 'documents' && target.index.documents) {
        const idsToDelete = [];
        if (typeof target.index.documents.list === 'function') {
          let paginationToken;
          do {
            const page = await withTimeout(
              target.index.documents.list({ prefix, paginationToken }),
              OP_TIMEOUT_MS,
              'Pinecone list documents'
            );
            for (const doc of page?.documents || []) {
              const id = doc?._id || doc?.id;
              if (id) idsToDelete.push(id);
            }
            paginationToken = page?.pagination?.next;
          } while (paginationToken && idsToDelete.length < 500);
        }

        if (idsToDelete.length > 0) {
          await withTimeout(
            target.index.documents.delete({ ids: idsToDelete }),
            OP_TIMEOUT_MS,
            'Pinecone delete documents'
          );
        } else {
          await withTimeout(
            target.index.documents.delete({
              filter: { conversationId: { $eq: cleanConversationId } },
            }),
            OP_TIMEOUT_MS,
            'Pinecone delete documents by filter'
          );
        }
        return { deleted: true };
      }

      let deletedViaIds = false;
      if (typeof target.index.listPaginated === 'function') {
        try {
          let paginationToken;
          const idsToDelete = [];
          do {
            const page = await withTimeout(
              target.index.listPaginated({ prefix, paginationToken }),
              OP_TIMEOUT_MS,
              'Pinecone list vectors'
            );
            for (const vec of page?.vectors || []) {
              if (vec?.id) idsToDelete.push(vec.id);
            }
            paginationToken = page?.pagination?.next;
          } while (paginationToken && idsToDelete.length < 500);

          if (idsToDelete.length > 0 && typeof target.index.deleteMany === 'function') {
            await withTimeout(
              target.index.deleteMany({ ids: idsToDelete }),
              OP_TIMEOUT_MS,
              'Pinecone delete vectors'
            );
          }
          deletedViaIds = true;
        } catch {
          // Pod-based indexes do not support listPaginated; fall through to filter deletion
        }
      }

      if (!deletedViaIds && typeof target.index.deleteMany === 'function') {
        await withTimeout(
          target.index.deleteMany({
            filter: { conversationId: { $eq: cleanConversationId } },
          }),
          OP_TIMEOUT_MS,
          'Pinecone delete by filter'
        );
      }

      return { deleted: true };
    } catch (err) {
      console.warn(`[Pinecone Delete Warning] ${formatSafeError(err)}`);
      return { deleted: false, reason: 'error' };
    }
  }

  return {
    type: 'pinecone',
    isConfigured,
    isReady,
    upsertTurnMemory,
    queryRelevantMemories,
    deleteConversationMemories,
  };
}
