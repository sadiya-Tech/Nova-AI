// Nova AI — Stage 9 Reliability, Error Handling & Loading States
// All Gemini calls and database storage go strictly through the secure Express backend.

const CHAT_ENDPOINT = '/api/chat';
const CONVERSATIONS_ENDPOINT = '/api/conversations';
const HEALTH_ENDPOINT = '/api/health';
const MAX_INPUT_HEIGHT = 170;
const MOBILE_BREAKPOINT = 760;
const SUGGESTION_GUARD_MS = 350;
const MAX_HISTORY_MESSAGES = 20;
const MAX_CONTEXT_CHARS = 14000;
const MAX_TITLE_LENGTH = 32;
const REQUEST_TIMEOUT_MS = 35000;

// ---------------------------------------------------------------------------
// DOM References
// ---------------------------------------------------------------------------
const sidebar = document.getElementById('sidebar');
const menuBtn = document.getElementById('menuBtn');
const newChatBtn = document.getElementById('newChat');
const assistantNavBtn = document.getElementById('assistantNavBtn');
const clearHistoryBtn = document.getElementById('clearHistory');
const themeBtn = document.getElementById('themeBtn');
const modelPill = document.querySelector('.model-pill');
const input = document.getElementById('messageInput');
const sendBtn = document.getElementById('sendBtn');
const chatArea = document.getElementById('chatArea');
const welcome = document.getElementById('welcome');
const historyList = document.getElementById('historyList');
const toast = document.getElementById('toast');
const suggestionButtons = document.querySelectorAll('.suggestion');

// ---------------------------------------------------------------------------
// ID & Data Model Helpers
// ---------------------------------------------------------------------------
let fallbackCounter = 0;

function generateId(prefix) {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}_${crypto.randomUUID()}`;
  }
  fallbackCounter += 1;
  return `${prefix}_${Date.now()}_${fallbackCounter}`;
}

function createConversation() {
  const now = new Date().toISOString();
  return {
    id: generateId('conv'),
    title: 'New chat',
    titleLocked: false,
    messages: [],
    createdAt: now,
    updatedAt: now,
    isPersisted: false,
  };
}

function createMessage(role, content, { isError = false, id, timestamp, retryForUserMessageId = null } = {}) {
  return {
    id: id || generateId('msg'),
    role,
    content,
    timestamp: timestamp || new Date().toISOString(),
    isError: Boolean(isError),
    retryForUserMessageId,
  };
}

function generateConversationTitle(text) {
  const singleLine = text.replace(/\s+/g, ' ').trim();
  if (!singleLine) return 'New chat';
  if (singleLine.length <= MAX_TITLE_LENGTH) {
    return singleLine;
  }
  return singleLine.slice(0, MAX_TITLE_LENGTH).trimEnd() + '…';
}

function buildContextHistory(conversation, excludeMessageId = null) {
  if (!conversation || !Array.isArray(conversation.messages)) return [];

  const eligible = conversation.messages.filter(
    (msg) =>
      msg.id !== excludeMessageId &&
      !msg.isError &&
      (msg.role === 'user' || msg.role === 'assistant') &&
      typeof msg.content === 'string' &&
      msg.content.trim().length > 0
  );

  const selected = [];
  let totalChars = 0;

  for (let i = eligible.length - 1; i >= 0; i -= 1) {
    if (selected.length >= MAX_HISTORY_MESSAGES) break;
    const item = eligible[i];
    const cleanContent = item.content.trim();
    if (totalChars + cleanContent.length > MAX_CONTEXT_CHARS) break;
    selected.push({ role: item.role, content: cleanContent });
    totalChars += cleanContent.length;
  }

  return selected.reverse();
}

function isBrowserOffline() {
  return typeof navigator !== 'undefined' && navigator.onLine === false;
}

// ---------------------------------------------------------------------------
// Application State
// ---------------------------------------------------------------------------
const state = {
  conversations: [],
  activeConversation: createConversation(),
  isSubmitting: false,
  isLoadingHistory: false,
  historyError: null,
  isSidebarOpen: false,
  activeRequestId: 0,
  activeAbortController: null,
  activeTimeoutTimer: null,
  lastSuggestionPrompt: '',
  lastSuggestionAt: 0,
};

let toastTimer = null;

// ---------------------------------------------------------------------------
// UI Helpers
// ---------------------------------------------------------------------------
function showToast(message) {
  toast.textContent = message;
  toast.style.display = 'block';
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toast.style.display = 'none';
  }, 3000);
}

function setSidebarOpen(isOpen) {
  state.isSidebarOpen = isOpen;
  sidebar.classList.toggle('open', isOpen);
  menuBtn.setAttribute('aria-expanded', String(isOpen));
  menuBtn.setAttribute('aria-label', isOpen ? 'Close menu' : 'Open menu');
}

function updateComposerState() {
  const isEmpty = input.value.trim().length === 0;
  sendBtn.disabled = isEmpty || state.isSubmitting;
}

function resizeInput() {
  if (input.value.length === 0) {
    input.style.height = '';
    return;
  }
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight, MAX_INPUT_HEIGHT) + 'px';
}

function createMessageElement(message, conversation) {
  const row = document.createElement('div');
  row.className = message.isError
    ? `message ${message.role} error`
    : `message ${message.role}`;
  row.dataset.messageId = message.id;

  const avatar = document.createElement('div');
  avatar.className = 'message-avatar';
  avatar.setAttribute('aria-hidden', 'true');
  avatar.textContent = message.role === 'user' ? 'You' : '✦';

  const bubble = document.createElement('div');
  bubble.className = 'bubble';

  // Safe text node rendering (never injects HTML from API or AI output)
  const textNode = document.createElement('div');
  textNode.textContent = message.content;
  bubble.appendChild(textNode);

  // Manual Retry button for failed assistant replies (never duplicates user message)
  if (message.isError && message.role === 'assistant' && message.retryForUserMessageId) {
    const retryBtn = document.createElement('button');
    retryBtn.type = 'button';
    retryBtn.className = 'retry-btn';
    retryBtn.textContent = '↻ Retry';
    retryBtn.disabled = state.isSubmitting;
    retryBtn.addEventListener('click', () => {
      retryFailedMessage(conversation, message.retryForUserMessageId, message.id);
    });
    bubble.appendChild(retryBtn);
  }

  row.append(avatar, bubble);
  return row;
}

function createLoadingElement(label = 'Nova AI is thinking...') {
  const row = document.createElement('div');
  row.className = 'message assistant loading';
  row.setAttribute('data-loading', '');

  const avatar = document.createElement('div');
  avatar.className = 'message-avatar';
  avatar.setAttribute('aria-hidden', 'true');
  avatar.textContent = '✦';

  const bubble = document.createElement('div');
  bubble.className = 'bubble';

  const typing = document.createElement('span');
  typing.className = 'typing';
  typing.textContent = label;

  bubble.appendChild(typing);
  row.append(avatar, bubble);
  return row;
}

function removeLoadingIndicators() {
  const loaders = chatArea.querySelectorAll
    ? chatArea.querySelectorAll('[data-loading]')
    : [];
  if (loaders && loaders.length > 0) {
    loaders.forEach((node) => node.remove());
    return;
  }
  const single = chatArea.querySelector ? chatArea.querySelector('[data-loading]') : null;
  if (single) single.remove();
}

function setRetryButtonsDisabled(disabled) {
  if (!chatArea.querySelectorAll) return;
  chatArea.querySelectorAll('.retry-btn').forEach((btn) => {
    btn.disabled = disabled;
  });
}

function syncViewVisibility() {
  const hasMessages = Boolean(
    state.activeConversation &&
      Array.isArray(state.activeConversation.messages) &&
      state.activeConversation.messages.length > 0
  );
  welcome.style.display = hasMessages ? 'none' : 'block';
  welcome.setAttribute('aria-hidden', String(hasMessages));
  chatArea.style.display = hasMessages ? 'flex' : 'none';
  chatArea.setAttribute('aria-hidden', String(!hasMessages));
}

function clearElement(el) {
  if (typeof el.replaceChildren === 'function') {
    el.replaceChildren();
    return;
  }
  while (el.firstChild) {
    el.removeChild(el.firstChild);
  }
  if (Array.isArray(el.children)) {
    el.children.length = 0;
  }
}

function renderActiveMessages({ scrollToLatest = false } = {}) {
  clearElement(chatArea);
  let lastRow = null;

  if (state.activeConversation && Array.isArray(state.activeConversation.messages)) {
    state.activeConversation.messages.forEach((msg) => {
      lastRow = createMessageElement(msg, state.activeConversation);
      chatArea.appendChild(lastRow);
    });
  }

  syncViewVisibility();

  if (scrollToLatest && lastRow) {
    lastRow.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }
}

function upsertConversationSummary(summary) {
  if (!summary || !summary.id) return;
  const existingIndex = state.conversations.findIndex((c) => c.id === summary.id);
  const normalized = {
    id: summary.id,
    title: summary.title || 'New chat',
    titleLocked: Boolean(summary.titleLocked),
    createdAt: summary.createdAt || new Date().toISOString(),
    updatedAt: summary.updatedAt || new Date().toISOString(),
    messageCount: Number(summary.messageCount ?? 0),
    isPersisted: true,
  };

  if (existingIndex >= 0) {
    state.conversations[existingIndex] = {
      ...state.conversations[existingIndex],
      ...normalized,
    };
  } else {
    state.conversations.push(normalized);
  }
}

function appendMessageToConversation(conversation, role, content, options = {}) {
  const message = createMessage(role, content, options);

  if (conversation.messages.some((m) => m.id === message.id)) {
    return null;
  }

  conversation.messages.push(message);
  conversation.updatedAt = message.timestamp;

  if (role === 'user' && !conversation.titleLocked) {
    conversation.title = generateConversationTitle(content);
    conversation.titleLocked = true;
  }

  if (state.activeConversation && state.activeConversation.id === conversation.id) {
    syncViewVisibility();
    const row = createMessageElement(message, conversation);
    chatArea.appendChild(row);
    if (options.shouldScroll !== false) {
      row.scrollIntoView({ behavior: 'smooth', block: 'end' });
    }
  }

  return message;
}

function removeMessageFromConversation(conversation, messageId) {
  if (!conversation || !messageId) return;
  conversation.messages = conversation.messages.filter((m) => m.id !== messageId);
  if (state.activeConversation && state.activeConversation.id === conversation.id) {
    renderActiveMessages();
  }
}

function cancelActiveRequest() {
  state.activeRequestId += 1;
  if (state.activeTimeoutTimer) {
    clearTimeout(state.activeTimeoutTimer);
    state.activeTimeoutTimer = null;
  }
  if (state.activeAbortController) {
    state.activeAbortController.abort();
    state.activeAbortController = null;
  }
  state.isSubmitting = false;
  removeLoadingIndicators();
  setRetryButtonsDisabled(false);
  updateComposerState();
}

// ---------------------------------------------------------------------------
// Backend API Helpers (Status + Persistent History with Loading States)
// ---------------------------------------------------------------------------
async function syncBackendStatus() {
  if (!modelPill) return;
  if (isBrowserOffline()) {
    modelPill.textContent = '✦ \u00A0 Offline — check connection';
    return;
  }
  try {
    const res = await fetch(HEALTH_ENDPOINT);
    if (!res.ok) throw new Error('Health check failed');
    const data = await res.json();
    if (data && data.databaseReady === false) {
      modelPill.textContent = '✦ \u00A0 Storage unavailable';
    } else if (data && data.geminiConfigured) {
      modelPill.textContent = `✦ \u00A0 Gemini connected · ${data.model || 'active'}`;
    } else {
      modelPill.textContent = '✦ \u00A0 Gemini API key not configured';
    }
  } catch {
    modelPill.textContent = '✦ \u00A0 Backend unavailable';
  }
}

async function loadSavedConversations() {
  state.isLoadingHistory = true;
  state.historyError = null;
  if (state.conversations.length === 0) {
    renderHistoryList();
  }

  if (isBrowserOffline()) {
    state.isLoadingHistory = false;
    state.historyError = 'Offline — could not load saved chats';
    if (state.conversations.length === 0) {
      renderHistoryList();
    }
    showToast('You appear to be offline. Saved history could not be loaded.');
    return false;
  }

  try {
    const res = await fetch(CONVERSATIONS_ENDPOINT);
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }

    let data = null;
    try {
      data = await res.json();
    } catch {
      data = null;
    }

    if (!data || data.success !== true || !Array.isArray(data.conversations)) {
      throw new Error('Malformed conversation list response');
    }

    state.conversations = data.conversations.map((item) => ({
      id: item.id,
      title: item.title || 'New chat',
      titleLocked: Boolean(item.titleLocked),
      createdAt: item.createdAt,
      updatedAt: item.updatedAt,
      messageCount: Number(item.messageCount ?? 0),
      isPersisted: true,
    }));

    state.historyError = null;
    state.isLoadingHistory = false;
    renderHistoryList();
    return true;
  } catch {
    state.isLoadingHistory = false;
    state.historyError = 'Could not load saved chats';
    // Never replace valid displayed history with an empty list on transient failure
    if (state.conversations.length === 0) {
      renderHistoryList();
    }
    showToast('Unable to load saved conversation history.');
    return false;
  }
}

// ---------------------------------------------------------------------------
// Sidebar & Conversation Switching
// ---------------------------------------------------------------------------
function updateActiveSidebarHighlight() {
  const activeId = state.activeConversation ? state.activeConversation.id : null;
  const isSavedActive = state.conversations.some((c) => c.id === activeId);

  assistantNavBtn.classList.toggle('active', !isSavedActive);
  if (!isSavedActive) {
    assistantNavBtn.setAttribute('aria-current', 'page');
  } else {
    assistantNavBtn.removeAttribute('aria-current');
  }

  historyList.querySelectorAll('.history-item[data-conversation-id]').forEach((item) => {
    const isActive = item.dataset.conversationId === activeId;
    item.classList.toggle('active', isActive);
    if (isActive) {
      item.setAttribute('aria-current', 'true');
    } else {
      item.removeAttribute('aria-current');
    }
  });
}

function renderHistoryList() {
  clearElement(historyList);

  if (state.conversations.length === 0) {
    const placeholder = document.createElement('div');
    placeholder.className = 'history-item history-empty';
    if (state.isLoadingHistory) {
      placeholder.setAttribute('data-history-loading', '');
      placeholder.textContent = 'Loading conversations…';
    } else if (state.historyError) {
      placeholder.setAttribute('data-history-error', '');
      placeholder.textContent = state.historyError;
    } else {
      placeholder.setAttribute('data-empty', '');
      placeholder.textContent = 'Your chats will appear here';
    }
    historyList.appendChild(placeholder);
    updateActiveSidebarHighlight();
    return;
  }

  [...state.conversations]
    .sort((a, b) => String(b.updatedAt || '').localeCompare(String(a.updatedAt || '')))
    .forEach((convo) => {
      const item = document.createElement('button');
      item.type = 'button';
      item.className = 'history-item';
      item.dataset.conversationId = convo.id;
      item.title = convo.title;
      item.textContent = '◷  ' + convo.title;
      item.addEventListener('click', () => selectConversation(convo.id));
      historyList.appendChild(item);
    });

  updateActiveSidebarHighlight();
}

async function selectConversation(conversationId) {
  cancelActiveRequest();
  setSidebarOpen(false);

  if (isBrowserOffline()) {
    showToast('You are offline. Cannot load this conversation right now.');
    return;
  }

  const requestId = ++state.activeRequestId;

  try {
    const res = await fetch(`${CONVERSATIONS_ENDPOINT}/${encodeURIComponent(conversationId)}`);
    if (requestId !== state.activeRequestId) return;

    let data = null;
    try {
      data = await res.json();
    } catch {
      data = null;
    }

    if (!res.ok || !data || data.success !== true || !data.conversation) {
      if (res.status === 404) {
        state.conversations = state.conversations.filter((c) => c.id !== conversationId);
        renderHistoryList();
        showToast('Conversation no longer exists.');
      } else {
        showToast('Unable to load that conversation. Please try again.');
      }
      return;
    }

    const loaded = data.conversation;
    state.activeConversation = {
      id: loaded.id,
      title: loaded.title || 'New chat',
      titleLocked: Boolean(loaded.titleLocked),
      createdAt: loaded.createdAt,
      updatedAt: loaded.updatedAt,
      isPersisted: true,
      messages: Array.isArray(loaded.messages)
        ? loaded.messages.map((m) =>
            createMessage(m.role, m.content, {
              id: m.id,
              timestamp: m.timestamp,
              isError: false,
            })
          )
        : [],
    };

    upsertConversationSummary(loaded);
    renderHistoryList();
    renderActiveMessages({ scrollToLatest: true });
    input.focus();
  } catch {
    if (requestId !== state.activeRequestId) return;
    showToast('Unable to reach server to load conversation.');
  }
}

// ---------------------------------------------------------------------------
// Core Chat Actions (Send + Safe Manual Retry)
// ---------------------------------------------------------------------------
function startNewChat({ focusInput = true } = {}) {
  cancelActiveRequest();
  state.activeConversation = createConversation();
  state.lastSuggestionPrompt = '';
  state.lastSuggestionAt = 0;

  renderActiveMessages();
  updateActiveSidebarHighlight();

  input.value = '';
  resizeInput();
  updateComposerState();
  setSidebarOpen(false);

  window.scrollTo({ top: 0, behavior: 'smooth' });
  if (focusInput) {
    input.focus();
  }
}

async function clearCurrentChat() {
  cancelActiveRequest();
  const current = state.activeConversation;
  const hadMessages = Boolean(current && current.messages.length > 0);
  const wasPersisted = Boolean(current && current.isPersisted);

  if (wasPersisted && current) {
    if (isBrowserOffline()) {
      showToast('You are offline. Cannot delete saved chat right now.');
      return;
    }
    try {
      const res = await fetch(`${CONVERSATIONS_ENDPOINT}/${encodeURIComponent(current.id)}`, {
        method: 'DELETE',
      });
      if (!res.ok && res.status !== 404) {
        showToast('Could not clear saved conversation.');
        return;
      }
      state.conversations = state.conversations.filter((c) => c.id !== current.id);
    } catch {
      showToast('Unable to reach server to clear conversation.');
      return;
    }
  }

  state.activeConversation = createConversation();
  state.lastSuggestionPrompt = '';
  state.lastSuggestionAt = 0;

  renderHistoryList();
  renderActiveMessages();

  input.value = '';
  resizeInput();
  updateComposerState();
  setSidebarOpen(false);

  window.scrollTo({ top: 0, behavior: 'smooth' });
  showToast(hadMessages || wasPersisted ? 'Current chat cleared.' : 'No active chat to clear.');
}

function getFriendlyErrorMessage(err, serverData, status, { timedOut = false } = {}) {
  if (timedOut) {
    return 'The request timed out before Nova AI could respond. Please try again.';
  }
  if (isBrowserOffline()) {
    return 'You appear to be offline. Please check your internet connection and try again.';
  }
  if (serverData && typeof serverData.error === 'string' && serverData.error.trim()) {
    return serverData.error.trim();
  }
  if (status === 429) {
    return 'Rate limit reached. Please wait a moment and try again.';
  }
  if (status === 504) {
    return 'The request to Nova AI timed out. Please try again.';
  }
  if (status === 503) {
    return 'Nova AI service or storage is temporarily unavailable. Please try again.';
  }
  if (status >= 500) {
    return 'The Nova AI server encountered an error. Please try again.';
  }
  if (err && (err.name === 'TypeError' || /fetch|network/i.test(err.message || ''))) {
    return 'Unable to reach the Nova AI server. Please check your connection and try again.';
  }
  return 'Something went wrong while generating a response. Please try again.';
}

async function sendTurn(targetConversation, userMessage) {
  const requestId = ++state.activeRequestId;
  const controller = new AbortController();
  let timedOut = false;

  state.activeAbortController = controller;
  state.isSubmitting = true;
  setRetryButtonsDisabled(true);
  updateComposerState();

  const history = buildContextHistory(targetConversation, userMessage.id);

  const loadingRow = createLoadingElement('Nova AI is thinking...');
  chatArea.appendChild(loadingRow);
  loadingRow.scrollIntoView({ behavior: 'smooth', block: 'end' });

  state.activeTimeoutTimer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, REQUEST_TIMEOUT_MS);

  try {
    if (isBrowserOffline()) {
      userMessage.isError = true;
      appendMessageToConversation(
        targetConversation,
        'assistant',
        'You appear to be offline. Please check your internet connection and try again.',
        { isError: true, retryForUserMessageId: userMessage.id }
      );
      showToast('You are offline.');
      return false;
    }

    const response = await fetch(CHAT_ENDPOINT, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        conversationId: targetConversation.id,
        userMessageId: userMessage.id,
        message: userMessage.content,
        history,
      }),
      signal: controller.signal,
    });

    if (
      requestId !== state.activeRequestId ||
      !state.activeConversation ||
      state.activeConversation.id !== targetConversation.id
    ) {
      return false;
    }

    let data = null;
    try {
      data = await response.json();
    } catch {
      data = null;
    }

    if (data && data.conversationId && data.conversationId !== targetConversation.id) {
      return false;
    }

    if (!response.ok || !data || data.success !== true) {
      userMessage.isError = true;
      const errorMessage = getFriendlyErrorMessage(null, data, response.status);
      appendMessageToConversation(targetConversation, 'assistant', errorMessage, {
        isError: true,
        retryForUserMessageId: userMessage.id,
      });
      showToast('Could not get a response from Nova AI.');
      return false;
    }

    const reply = typeof data.response === 'string' ? data.response.trim() : '';
    if (!reply) {
      userMessage.isError = true;
      appendMessageToConversation(
        targetConversation,
        'assistant',
        'Nova AI returned an empty response. Please try again.',
        { isError: true, retryForUserMessageId: userMessage.id }
      );
      showToast('Received an empty response.');
      return false;
    }

    // Success: restore valid flag so future turns include this user message in context
    userMessage.isError = false;
    if (data.userMessage && data.userMessage.timestamp) {
      userMessage.timestamp = data.userMessage.timestamp;
    }

    appendMessageToConversation(targetConversation, 'assistant', reply, {
      id: data.assistantMessage ? data.assistantMessage.id : undefined,
      timestamp: data.assistantMessage ? data.assistantMessage.timestamp : undefined,
    });

    if (data.conversation) {
      targetConversation.title = data.conversation.title || targetConversation.title;
      targetConversation.titleLocked = Boolean(data.conversation.titleLocked);
      targetConversation.createdAt = data.conversation.createdAt || targetConversation.createdAt;
      targetConversation.updatedAt = data.conversation.updatedAt || targetConversation.updatedAt;
      targetConversation.isPersisted = true;
      upsertConversationSummary(data.conversation);
      renderHistoryList();
    }

    return true;
  } catch (err) {
    if (requestId !== state.activeRequestId) return false;
    if (err && err.name === 'AbortError' && !timedOut) return false;

    userMessage.isError = true;
    const errorMessage = getFriendlyErrorMessage(err, null, 0, { timedOut });
    appendMessageToConversation(targetConversation, 'assistant', errorMessage, {
      isError: true,
      retryForUserMessageId: userMessage.id,
    });
    showToast(timedOut ? 'Request timed out.' : 'Connection error. Please try again.');
    return false;
  } finally {
    if (state.activeTimeoutTimer) {
      clearTimeout(state.activeTimeoutTimer);
      state.activeTimeoutTimer = null;
    }
    if (requestId === state.activeRequestId) {
      removeLoadingIndicators();
      state.activeAbortController = null;
      state.isSubmitting = false;
      setRetryButtonsDisabled(false);
      updateComposerState();
    }
  }
}

async function submitMessage(value = input.value) {
  if (state.isSubmitting) return false;

  const text = String(value).trim();
  if (!text) {
    updateComposerState();
    return false;
  }

  const targetConversation = state.activeConversation;
  if (!targetConversation) return false;

  const userMessage = appendMessageToConversation(targetConversation, 'user', text, {
    shouldScroll: false,
  });
  if (!userMessage) return false;

  input.value = '';
  resizeInput();
  return sendTurn(targetConversation, userMessage);
}

async function retryFailedMessage(conversation, userMessageId, errorMessageId) {
  if (state.isSubmitting || !conversation) return false;
  const userMessage = conversation.messages.find((m) => m.id === userMessageId && m.role === 'user');
  if (!userMessage) return false;

  // Remove old error bubble cleanly without duplicating the original user message
  removeMessageFromConversation(conversation, errorMessageId);
  return sendTurn(conversation, userMessage);
}

function handleSuggestionClick(button, event) {
  if (state.isSubmitting) return;
  if (event && event.detail > 1) return;

  const prompt = (button.dataset.prompt || '').trim();
  if (!prompt) return;

  const now = Date.now();
  if (
    prompt === state.lastSuggestionPrompt &&
    now - state.lastSuggestionAt < SUGGESTION_GUARD_MS
  ) {
    return;
  }

  state.lastSuggestionPrompt = prompt;
  state.lastSuggestionAt = now;

  input.value = prompt;
  resizeInput();
  updateComposerState();
  submitMessage(prompt);
}

// ---------------------------------------------------------------------------
// Event Listeners
// ---------------------------------------------------------------------------
sendBtn.addEventListener('click', () => {
  submitMessage();
});

input.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    submitMessage();
  }
});

input.addEventListener('input', () => {
  resizeInput();
  updateComposerState();
});

suggestionButtons.forEach((button) => {
  button.addEventListener('click', (event) => handleSuggestionClick(button, event));
});

newChatBtn.addEventListener('click', () => {
  startNewChat();
});

assistantNavBtn.addEventListener('click', () => {
  setSidebarOpen(false);
  input.focus();
});

clearHistoryBtn.addEventListener('click', () => {
  clearCurrentChat();
});

menuBtn.addEventListener('click', () => {
  setSidebarOpen(!state.isSidebarOpen);
});

document.addEventListener('click', (e) => {
  if (!state.isSidebarOpen) return;
  if (!sidebar.contains(e.target) && !menuBtn.contains(e.target)) {
    setSidebarOpen(false);
  }
});

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && state.isSidebarOpen) {
    setSidebarOpen(false);
    menuBtn.focus();
  }
});

window.addEventListener('resize', () => {
  if (window.innerWidth > MOBILE_BREAKPOINT && state.isSidebarOpen) {
    setSidebarOpen(false);
  }
});

window.addEventListener('offline', () => {
  syncBackendStatus();
  showToast('Internet connection lost.');
});

window.addEventListener('online', () => {
  syncBackendStatus();
  loadSavedConversations();
});

themeBtn.addEventListener('click', () => {
  showToast('This preview uses the dark theme.');
});

// ---------------------------------------------------------------------------
// Initialize
// ---------------------------------------------------------------------------
renderHistoryList();
syncViewVisibility();
updateComposerState();
syncBackendStatus();
loadSavedConversations();
