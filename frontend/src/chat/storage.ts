import type { ChatMessage } from './types'

// Memory model (user decision, 2026-12-09): past chats are listed in a sidebar, like Claude.
// - Each chat is kept in this browser's localStorage, so it survives closing the tab, and is
//   dropped 24 h after its LAST message. The server forgets a conversation after the same 24 h
//   of inactivity (rag/ api.py sweeper), so a listed chat can always be continued.
// - Deleting a chat removes only this browser's copy. The server copy expires on its own and
//   the Langfuse traces are kept.
// - Which chat a tab has open lives in sessionStorage: a reload reopens it, a new tab starts
//   a fresh chat.
// - The anonymous user id (localStorage) only lets Langfuse group one visitor's chats.
const INDEX_KEY = 'ccc.chat.index'
const CHAT_PREFIX = 'ccc.chat.c.'
const CURRENT_KEY = 'ccc.chat.thread'
const USER_KEY = 'ccc.chat.user'
// Pre-sidebar storage (one transcript per tab in sessionStorage); imported once, then removed.
const LEGACY_MESSAGES_KEY = 'ccc.chat.messages'

export const CHAT_TTL_MS = 24 * 60 * 60 * 1000
const MAX_CHATS = 30
const MAX_STORED_MESSAGES = 60
const MAX_STORED_ROWS = 200 // keeps localStorage well under its ~5 MB quota
const TITLE_CHARS = 80

export interface ChatSummary {
  id: string
  title: string
  updatedAt: number // time of the last message, ms
}

export function newId(): string {
  if (typeof crypto !== 'undefined' && 'randomUUID' in crypto) return crypto.randomUUID()
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`
}

function read(storage: Storage, key: string): string | null {
  try {
    return storage.getItem(key)
  } catch {
    return null // storage blocked (private mode, policy)
  }
}

function write(storage: Storage, key: string, value: string): boolean {
  try {
    storage.setItem(key, value)
    return true
  } catch {
    return false // quota or blocked
  }
}

function remove(storage: Storage, key: string): void {
  try {
    storage.removeItem(key)
  } catch {
    /* blocked */
  }
}

function readIndex(): ChatSummary[] {
  const raw = read(localStorage, INDEX_KEY)
  if (!raw) return []
  try {
    const parsed = JSON.parse(raw) as ChatSummary[]
    return Array.isArray(parsed) ? parsed.filter((c) => c && typeof c.id === 'string') : []
  } catch {
    return []
  }
}

function writeIndex(index: ChatSummary[]): boolean {
  return write(localStorage, INDEX_KEY, JSON.stringify(index))
}

/** Chats still within their 24 h, newest first. Expired ones are deleted on the way. */
export function listChats(now = Date.now()): ChatSummary[] {
  const index = readIndex()
  const live = index.filter((c) => now - c.updatedAt < CHAT_TTL_MS)
  if (live.length !== index.length) {
    for (const c of index) if (!live.includes(c)) remove(localStorage, CHAT_PREFIX + c.id)
    writeIndex(live)
  }
  return live.sort((a, b) => b.updatedAt - a.updatedAt)
}

export function loadChat(id: string): ChatMessage[] {
  const raw = read(localStorage, CHAT_PREFIX + id)
  if (!raw) return []
  try {
    const parsed = JSON.parse(raw) as ChatMessage[]
    // A reload or chat switch mid-answer leaves a pending message behind: show it as stopped.
    return parsed.map((m) => (m.pending ? { ...m, pending: false, stopped: true } : m))
  } catch {
    return []
  }
}

function slim(messages: ChatMessage[]): ChatMessage[] {
  return messages.slice(-MAX_STORED_MESSAGES).map((m) => {
    if (!m.table && !m.chart) return m
    const rows = m.table?.rows.slice(0, MAX_STORED_ROWS)
    const chart = m.chart && { ...m.chart, data: { values: rows ?? [] } }
    return { ...m, table: m.table && { ...m.table, rows: rows ?? [] }, chart }
  })
}

function titleOf(messages: ChatMessage[]): string {
  const first = messages.find((m) => m.role === 'user')?.content.trim() ?? 'New chat'
  const line = first.replace(/\s+/g, ' ')
  return line.length > TITLE_CHARS ? `${line.slice(0, TITLE_CHARS - 1)}…` : line
}

/** Save a chat's transcript. A chat with no messages is not listed. */
export function saveChat(id: string, messages: ChatMessage[]): void {
  if (messages.length === 0) return
  const updatedAt = Math.max(...messages.map((m) => m.at ?? 0)) || Date.now()
  const summary: ChatSummary = { id, title: titleOf(messages), updatedAt }
  const payload = JSON.stringify(slim(messages))

  let index = listChats().filter((c) => c.id !== id)
  index = [summary, ...index].slice(0, MAX_CHATS)
  // Out of room: drop the oldest other chats until this one fits.
  while (!write(localStorage, CHAT_PREFIX + id, payload)) {
    const oldest = index.length > 1 ? index.pop() : undefined
    if (!oldest) return
    remove(localStorage, CHAT_PREFIX + oldest.id)
  }
  for (const c of readIndex()) {
    if (!index.some((k) => k.id === c.id)) remove(localStorage, CHAT_PREFIX + c.id)
  }
  writeIndex(index)
}

export function deleteChat(id: string): void {
  remove(localStorage, CHAT_PREFIX + id)
  writeIndex(readIndex().filter((c) => c.id !== id))
}

/** The chat this tab has open: kept across reloads, if it hasn't expired. */
export function getCurrentChatId(): string {
  const existing = read(sessionStorage, CURRENT_KEY)
  if (existing) {
    importLegacy(existing)
    const everSaved = readIndex().some((c) => c.id === existing)
    const live = listChats().some((c) => c.id === existing)
    // Reopen it if it's still live, or if it never had a message (nothing to expire yet).
    if (live || !everSaved) return existing
  }
  return startNewChat()
}

export function setCurrentChatId(id: string): void {
  write(sessionStorage, CURRENT_KEY, id)
}

export function startNewChat(): string {
  const id = newId()
  setCurrentChatId(id)
  return id
}

/** Move a transcript from the old per-tab storage into the chat list (once). */
function importLegacy(id: string): void {
  const raw = read(sessionStorage, LEGACY_MESSAGES_KEY)
  if (raw === null) return
  remove(sessionStorage, LEGACY_MESSAGES_KEY)
  try {
    const messages = (JSON.parse(raw) as ChatMessage[]).map((m) => ({ ...m, at: m.at ?? Date.now() }))
    if (messages.length > 0 && read(localStorage, CHAT_PREFIX + id) === null) saveChat(id, messages)
  } catch {
    /* unreadable: nothing to import */
  }
}

export function getUserId(): string {
  const existing = read(localStorage, USER_KEY)
  if (existing) return existing
  const id = newId()
  write(localStorage, USER_KEY, id)
  return id
}

/** True when another tab changed the chat list (for the `storage` event). */
export function isChatStorageKey(key: string | null): boolean {
  return key === null || key === INDEX_KEY || key.startsWith(CHAT_PREFIX)
}
