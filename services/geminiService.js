/**
 * Nova AI — Stage 5 Server-Side Gemini Service (@google/genai)
 *
 * Security rules:
 * - Reads GEMINI_API_KEY and GEMINI_MODEL strictly from server process.env.
 * - Never exposes, logs, or returns API keys or raw sensitive upstream errors.
 * - Uses the official @google/genai SDK Interactions API (ai.interactions.create)
 *   with store: false for stateless single-turn requests.
 */

import { GoogleGenAI } from '@google/genai';

export const DEFAULT_GEMINI_MODEL = 'gemini-3.5-flash-lite';
export const DEFAULT_EMBEDDING_MODEL = 'gemini-embedding-2';
export const MAX_PROMPT_LENGTH = 4000;
export const MAX_HISTORY_MESSAGES = 24;
export const MAX_CONTEXT_CHARS = 16000;
export const DEFAULT_TIMEOUT_MS = 30000;

const PLACEHOLDER_KEYS = new Set([
  'MY_GEMINI_API_KEY',
  'your_actual_api_key',
  'YOUR_GEMINI_API_KEY',
]);

const UNSUPPORTED_MODELS = new Set([
  'gemini-2.5-flash',
  'gemini-1.5-flash',
  'gemini-1.5-pro',
  'gemini-2.0-flash',
  'gemini-2.0-pro',
  'gemini-2.0-flash-thinking',
  'gemini-pro',
]);

export class GeminiServiceError extends Error {
  constructor(message, { status = 502, code = 'GEMINI_API_ERROR' } = {}) {
    super(message);
    this.name = 'GeminiServiceError';
    this.status = status;
    this.code = code;
  }
}

export function getConfiguredModel() {
  const configured = (process.env.GEMINI_MODEL || '').trim();
  if (!configured || UNSUPPORTED_MODELS.has(configured)) {
    return DEFAULT_GEMINI_MODEL;
  }
  return configured;
}

function resolveApiKey(overrideKey) {
  const key = (overrideKey !== undefined ? overrideKey : process.env.GEMINI_API_KEY || '').trim();
  if (!key || PLACEHOLDER_KEYS.has(key)) {
    return null;
  }
  return key;
}

export function isGeminiConfigured() {
  return Boolean(resolveApiKey());
}

/**
 * Strip any accidental key material from error strings before logging or returning.
 */
export function redactSecrets(text, secretKey = process.env.GEMINI_API_KEY) {
  let output = String(text || '');
  const extraSecrets = [secretKey, process.env.PINECONE_API_KEY, process.env.MONGODB_URI];
  for (const candidate of extraSecrets) {
    if (typeof candidate === 'string' && candidate.trim().length >= 8) {
      output = output.split(candidate.trim()).join('[REDACTED]');
    }
  }
  output = output.replace(/AIza[0-9A-Za-z_-]{16,}/g, '[REDACTED]');
  output = output.replace(/pcsk_[0-9A-Za-z_-]{12,}/g, '[REDACTED]');
  output = output.replace(/key=[0-9A-Za-z_.-]+/gi, 'key=[REDACTED]');
  output = output.replace(/x-goog-api-key['"]?\s*[:=]\s*['"]?[0-9A-Za-z_.-]+/gi, 'x-goog-api-key: [REDACTED]');
  output = output.replace(/api-key['"]?\s*[:=]\s*['"]?[0-9A-Za-z_.-]+/gi, 'api-key: [REDACTED]');
  output = output.replace(/Bearer\s+[0-9A-Za-z_.-]+/gi, 'Bearer [REDACTED]');
  output = output.replace(/mongodb(\+srv)?:\/\/[^@\s]+@/gi, 'mongodb$1://[REDACTED]@');
  return output;
}

/**
 * Instantiate the official GoogleGenAI server-side client.
 * Returns null if no valid API key is present.
 */
export function createGeminiClient({ apiKey } = {}) {
  const resolvedKey = resolveApiKey(apiKey);
  if (!resolvedKey) {
    return null;
  }
  return new GoogleGenAI({
    apiKey: resolvedKey,
    httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
  });
}

/**
 * Convert SDK, HTTP, or network errors into safe, user-friendly GeminiServiceError instances.
 */
export function classifyGeminiError(err) {
  if (err instanceof GeminiServiceError) {
    return err;
  }

  const statusNum = Number(err?.status || err?.statusCode || err?.code || 0);
  const rawMessage = redactSecrets(err?.message || '').toLowerCase();
  const errorCode = String(err?.code || err?.cause?.code || '').toUpperCase();

  // Invalid / missing / unauthorized API key
  if (
    rawMessage.includes('api_key_invalid') ||
    rawMessage.includes('api key not valid') ||
    rawMessage.includes('invalid api key') ||
    statusNum === 401
  ) {
    return new GeminiServiceError(
      'Invalid Gemini API key. Please check GEMINI_API_KEY in your server environment or Settings > Secrets.',
      { status: 401, code: 'INVALID_API_KEY' }
    );
  }

  // Permission denied
  if (rawMessage.includes('permission_denied') || statusNum === 403) {
    return new GeminiServiceError(
      'Gemini API access was denied. Verify your API key permissions in Settings > Secrets.',
      { status: 403, code: 'PERMISSION_DENIED' }
    );
  }

  // Rate limit / quota exceeded
  if (
    rawMessage.includes('resource_exhausted') ||
    rawMessage.includes('rate limit') ||
    rawMessage.includes('quota') ||
    statusNum === 429
  ) {
    return new GeminiServiceError(
      'Gemini API rate limit or quota exceeded. Please wait a moment and try again.',
      { status: 429, code: 'RATE_LIMITED' }
    );
  }

  // Model not found
  if (rawMessage.includes('not_found') || rawMessage.includes('not found') || statusNum === 404) {
    return new GeminiServiceError(
      `Configured Gemini model "${getConfiguredModel()}" was not found or is unsupported by the API.`,
      { status: 404, code: 'MODEL_NOT_FOUND' }
    );
  }

  // Request timeout (do not retry indefinitely)
  if (
    errorCode === 'ETIMEDOUT' ||
    rawMessage.includes('timed out') ||
    rawMessage.includes('timeout')
  ) {
    return new GeminiServiceError(
      'The request to Nova AI timed out. Please try again.',
      { status: 504, code: 'REQUEST_TIMEOUT' }
    );
  }

  // Network / connectivity failures
  const networkCodes = new Set([
    'ENOTFOUND',
    'ECONNREFUSED',
    'ECONNRESET',
    'EAI_AGAIN',
    'EHOSTUNREACH',
  ]);
  if (
    networkCodes.has(errorCode) ||
    rawMessage.includes('fetch failed') ||
    rawMessage.includes('network') ||
    rawMessage.includes('socket hang up')
  ) {
    return new GeminiServiceError(
      'Unable to reach the Gemini API due to a network issue. Please try again.',
      { status: 502, code: 'NETWORK_ERROR' }
    );
  }

  // Upstream 5xx error
  if (statusNum >= 500 && statusNum < 600) {
    return new GeminiServiceError(
      'The Gemini service is temporarily unavailable. Please try again.',
      { status: 502, code: 'UPSTREAM_ERROR' }
    );
  }

  // Bad request from upstream
  if (statusNum === 400) {
    return new GeminiServiceError(
      'The Gemini API rejected the request. Please check your prompt and model configuration.',
      { status: 400, code: 'BAD_REQUEST' }
    );
  }

  return new GeminiServiceError(
    'Failed to generate a response from Gemini. Please try again later.',
    { status: 502, code: 'GEMINI_API_ERROR' }
  );
}

function isRetryableError(classified) {
  return classified.code === 'NETWORK_ERROR' || classified.code === 'UPSTREAM_ERROR';
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Validate and normalize client-supplied prior conversation messages.
 * Rejects malformed objects, unexpected roles, empty strings, and oversized contexts.
 */
export function validateConversationHistory(history) {
  if (history === undefined || history === null) {
    return [];
  }

  if (!Array.isArray(history)) {
    throw new GeminiServiceError('Conversation history must be an array.', {
      status: 400,
      code: 'INVALID_HISTORY',
    });
  }

  if (history.length > MAX_HISTORY_MESSAGES) {
    throw new GeminiServiceError(
      `Conversation history cannot exceed ${MAX_HISTORY_MESSAGES} messages.`,
      { status: 400, code: 'HISTORY_TOO_LONG' }
    );
  }

  const normalized = [];
  let totalChars = 0;

  for (const entry of history) {
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) {
      throw new GeminiServiceError('Each history item must be an object.', {
        status: 400,
        code: 'INVALID_HISTORY_ITEM',
      });
    }

    if (entry.role !== 'user' && entry.role !== 'assistant') {
      throw new GeminiServiceError('History message role must be "user" or "assistant".', {
        status: 400,
        code: 'INVALID_HISTORY_ROLE',
      });
    }

    if (typeof entry.content !== 'string') {
      throw new GeminiServiceError('History message content must be a string.', {
        status: 400,
        code: 'INVALID_HISTORY_CONTENT',
      });
    }

    const content = entry.content.trim();
    if (!content) {
      throw new GeminiServiceError('History message content cannot be empty.', {
        status: 400,
        code: 'EMPTY_HISTORY_CONTENT',
      });
    }

    if (content.length > MAX_PROMPT_LENGTH) {
      throw new GeminiServiceError(
        `History message content must be ${MAX_PROMPT_LENGTH} characters or fewer.`,
        { status: 400, code: 'HISTORY_CONTENT_TOO_LONG' }
      );
    }

    totalChars += content.length;
    if (totalChars > MAX_CONTEXT_CHARS) {
      throw new GeminiServiceError(
        `Total conversation context exceeds the ${MAX_CONTEXT_CHARS} character limit.`,
        { status: 400, code: 'CONTEXT_TOO_LARGE' }
      );
    }

    normalized.push({ role: entry.role, content });
  }

  return normalized;
}

/**
 * Send a single-turn or multi-turn prompt to Gemini via @google/genai Interactions API.
 */
export async function generateGeminiReply(
  prompt,
  {
    history = [],
    client,
    model,
    retries = 1,
    retryDelayMs = 250,
    timeoutMs = DEFAULT_TIMEOUT_MS,
    systemInstruction,
    thinkingLevel,
  } = {}
) {
  const cleanPrompt = typeof prompt === 'string' ? prompt.trim() : '';
  if (!cleanPrompt) {
    throw new GeminiServiceError('A non-empty prompt is required.', {
      status: 400,
      code: 'EMPTY_PROMPT',
    });
  }
  if (cleanPrompt.length > MAX_PROMPT_LENGTH) {
    throw new GeminiServiceError(
      `Prompt must be ${MAX_PROMPT_LENGTH} characters or fewer.`,
      { status: 400, code: 'PROMPT_TOO_LONG' }
    );
  }

  const normalizedHistory = validateConversationHistory(history);

  const ai = client !== undefined ? client : createGeminiClient();
  if (!ai) {
    throw new GeminiServiceError(
      'Gemini API key is not configured on the server. Set GEMINI_API_KEY in .env or Settings > Secrets.',
      { status: 503, code: 'MISSING_API_KEY' }
    );
  }

  const requestedModel = (model || '').trim();
  const targetModel =
    requestedModel && !UNSUPPORTED_MODELS.has(requestedModel)
      ? requestedModel
      : getConfiguredModel();

  const inputPayload =
    normalizedHistory.length > 0
      ? [
          ...normalizedHistory.map((item) => ({
            type: item.role === 'user' ? 'user_input' : 'model_output',
            content: [{ type: 'text', text: item.content }],
          })),
          { type: 'user_input', content: [{ type: 'text', text: cleanPrompt }] },
        ]
      : cleanPrompt;

  const payload = {
    model: targetModel,
    input: inputPayload,
    store: false,
  };

  if (typeof systemInstruction === 'string' && systemInstruction.trim()) {
    payload.system_instruction = systemInstruction.trim();
  }

  if (typeof thinkingLevel === 'string' && thinkingLevel.trim()) {
    payload.generation_config = { thinking_level: thinkingLevel.trim() };
  }

  let lastError = null;

  for (let attempt = 0; attempt <= retries; attempt += 1) {
    let timeoutHandle;
    try {
      const interaction = await Promise.race([
        ai.interactions.create(payload),
        new Promise((_, reject) => {
          timeoutHandle = setTimeout(() => {
            const timeoutErr = new Error('Gemini API request timed out');
            timeoutErr.code = 'ETIMEDOUT';
            reject(timeoutErr);
          }, timeoutMs);
        }),
      ]);

      const responseText =
        typeof interaction?.output_text === 'string' ? interaction.output_text.trim() : '';

      if (!responseText) {
        throw new GeminiServiceError('Gemini returned an empty response.', {
          status: 502,
          code: 'EMPTY_RESPONSE',
        });
      }

      return {
        text: responseText,
        model: targetModel,
      };
    } catch (err) {
      const classified = classifyGeminiError(err);
      lastError = classified;

      if (attempt < retries && isRetryableError(classified)) {
        await sleep(retryDelayMs * (attempt + 1));
        continue;
      }
      throw classified;
    } finally {
      clearTimeout(timeoutHandle);
    }
  }

  throw lastError || new GeminiServiceError('Gemini request failed.');
}

/**
 * Generate a dense vector embedding for text using @google/genai embedContent (`gemini-embedding-2`).
 */
export async function generateTextEmbedding(
  text,
  {
    client,
    model = DEFAULT_EMBEDDING_MODEL,
    outputDimensionality,
    timeoutMs = 15000,
  } = {}
) {
  const cleanText = typeof text === 'string' ? text.trim() : '';
  if (!cleanText) {
    throw new GeminiServiceError('A non-empty text string is required for embeddings.', {
      status: 400,
      code: 'EMPTY_EMBEDDING_INPUT',
    });
  }

  const ai = client !== undefined ? client : createGeminiClient();
  if (!ai) {
    throw new GeminiServiceError(
      'Gemini API key is not configured on the server.',
      { status: 503, code: 'MISSING_API_KEY' }
    );
  }

  const targetModel = (model || DEFAULT_EMBEDDING_MODEL).trim() || DEFAULT_EMBEDDING_MODEL;
  const embedRequest = {
    model: targetModel,
    contents: [cleanText.slice(0, MAX_PROMPT_LENGTH)],
  };
  if (
    Number.isInteger(outputDimensionality) &&
    outputDimensionality > 0 &&
    outputDimensionality <= 3072
  ) {
    embedRequest.config = { outputDimensionality };
  }

  let timeoutHandle;
  try {
    const result = await Promise.race([
      ai.models.embedContent(embedRequest),
      new Promise((_, reject) => {
        timeoutHandle = setTimeout(() => {
          const timeoutErr = new Error('Gemini embedding request timed out');
          timeoutErr.code = 'ETIMEDOUT';
          reject(timeoutErr);
        }, timeoutMs);
      }),
    ]);

    const rawValues =
      result?.embeddings?.[0]?.values ||
      result?.embedding?.values ||
      null;

    if (!Array.isArray(rawValues) || rawValues.length === 0) {
      throw new GeminiServiceError('Gemini returned an empty embedding vector.', {
        status: 502,
        code: 'EMPTY_EMBEDDING',
      });
    }

    const values = rawValues.map((num) => Number(num));
    if (values.some((num) => !Number.isFinite(num))) {
      throw new GeminiServiceError('Gemini returned invalid non-finite embedding values.', {
        status: 502,
        code: 'INVALID_EMBEDDING',
      });
    }

    return {
      values,
      model: targetModel,
    };
  } catch (err) {
    throw classifyGeminiError(err);
  } finally {
    clearTimeout(timeoutHandle);
  }
}
