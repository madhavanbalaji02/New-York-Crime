import { useCallback, useEffect, useRef, useState } from 'react'
import { useLocation, useNavigate } from 'react-router'
import type { AssistantHealth } from '../api'
import { endpoints } from '../api'
import { PageHeader } from '../shell/PageHeader'
import { pageMeta } from '../seo/routes.mjs'
import { useApi } from '../useApi'
import { AssistantMessage } from '../components/chat/AssistantMessage'
import { ChartPanel } from '../components/chat/ChartPanel'
import { ChatSidebar } from '../components/chat/ChatSidebar'
import { FilterBar } from '../components/chat/FilterBar'
import { suggestedQuestions } from '../chat/examples'
import type { ChatSummary } from '../chat/storage'
import {
  deleteChat,
  getCurrentChatId,
  getUserId,
  isChatStorageKey,
  listChats,
  loadChat,
  newId,
  saveChat,
  setCurrentChatId,
  startNewChat,
} from '../chat/storage'
import { changeText, loadOptions, type FilterOptions, type Filters, type FilterState } from '../chat/filters'
import { ChatHttpError, streamChat, type Turn } from '../chat/stream'
import { busyMessage } from '../chat/retry'
import { nyToday } from '../forecast'
import { chunkRecovery } from '../shell/chunkRecovery'
import type {
  ChartSpec,
  ChatMessage,
  DoneEvent,
  QueryInfo,
  ResolvedInfo,
  Step,
  TableData,
} from '../chat/types'

const META = pageMeta('/chat')

// The /chat page: a streamed conversation with the crime-data assistant (rag/ service), with
// past chats in a sidebar. The server keeps each chat's context; this page keeps the
// transcripts in the browser for 24 h after their last message (see chat/storage.ts).

const MAX_CHARS = 1000
const EXPIRY_CHECK_MS = 60_000

export function ChatPage() {
  const [chatId, setChatId] = useState<string>(() => getCurrentChatId())
  const [messages, setMessages] = useState<ChatMessage[]>(() => loadChat(chatId))
  const [chats, setChats] = useState<ChatSummary[]>(() => listChats())
  const [drawerOpen, setDrawerOpen] = useState(false)
  // A question picked on the overview arrives in the router's state (never the URL): it fills
  // the box, unsent, and the state is cleared so a reload doesn't bring it back.
  const location = useLocation()
  const navigate = useNavigate()
  const draft = (location.state as { draft?: unknown } | null)?.draft
  const [input, setInput] = useState(() =>
    typeof draft === 'string' ? draft.slice(0, MAX_CHARS) : '',
  )
  useEffect(() => {
    if (draft !== undefined) navigate('.', { replace: true, state: null })
  }, [draft, navigate])
  const [busy, setBusy] = useState(false)
  const [panel, setPanel] = useState<ChatMessage | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const listEndRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)
  // Checked on load so a used-up AI quota is said up front, not after someone has typed.
  const health = useApi<AssistantHealth>(endpoints.assistantHealth())
  const quotaNotice = health.data?.ai && !health.data.ai.available ? health.data.ai.message : null

  // Unsaved work on screen (an answer still streaming, a question typed but not sent) would be
  // lost by a reload, so meanwhile a stale chart file shows a Reload button instead of
  // reloading by itself (chunkRecovery.ts).
  const unsaved = busy || input.trim() !== ''
  useEffect(() => (unsaved ? chunkRecovery.holdReload() : undefined), [unsaved])

  // Persist the transcript between answers (not on every streamed token).
  useEffect(() => {
    if (busy) return
    saveChat(chatId, messages)
    setChats(listChats())
  }, [chatId, messages, busy])

  // Drop expired chats while the page is open, and follow changes made in other tabs.
  useEffect(() => {
    const refresh = () => setChats(listChats())
    const timer = window.setInterval(refresh, EXPIRY_CHECK_MS)
    const onStorage = (e: StorageEvent) => isChatStorageKey(e.key) && refresh()
    window.addEventListener('storage', onStorage)
    return () => {
      window.clearInterval(timer)
      window.removeEventListener('storage', onStorage)
    }
  }, [])

  useEffect(() => {
    if (!drawerOpen) return
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && setDrawerOpen(false)
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [drawerOpen])

  // Follow the conversation as it grows.
  useEffect(() => {
    listEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages])

  const patch = useCallback((id: string, update: (m: ChatMessage) => ChatMessage) => {
    setMessages((prev) => prev.map((m) => (m.id === id ? update(m) : m)))
  }, [])

  // One turn: the visitor's side, then the answer as it streams. True when it was answered.
  const run = useCallback(
    async (shown: string, turn: Omit<Turn, 'thread_id' | 'user_id'>): Promise<boolean> => {
      if (busy) return false
      const fromFilters = 'filters' in turn
      let answered = false
      const botId = newId()
      const at = Date.now()
      setMessages((prev) => [
        ...prev,
        { id: newId(), role: 'user', content: shown, at },
        { id: botId, role: 'assistant', content: '', pending: true, step: 'planning', at, fromFilters },
      ])
      setBusy(true)
      const controller = new AbortController()
      abortRef.current = controller

      try {
        await streamChat(
          { ...turn, thread_id: chatId, user_id: getUserId() } as Turn,
          (event, data) => {
            switch (event) {
              case 'status':
                patch(botId, (m) => ({ ...m, step: (data as { step: Step }).step }))
                break
              case 'token':
                patch(botId, (m) => ({ ...m, content: m.content + (data as string) }))
                break
              case 'table':
                patch(botId, (m) => ({ ...m, table: data as TableData }))
                break
              case 'chart':
                patch(botId, (m) => ({ ...m, chart: data as ChartSpec }))
                break
              case 'query':
                patch(botId, (m) => ({ ...m, query: data as QueryInfo }))
                break
              case 'resolved':
                patch(botId, (m) => ({ ...m, resolved: data as ResolvedInfo }))
                break
              case 'filters':
                patch(botId, (m) => ({ ...m, filters: data as Filters }))
                break
              case 'error':
                patch(botId, (m) => ({ ...m, error: (data as { message: string }).message }))
                break
              case 'done': {
                const d = data as DoneEvent
                answered = d.outcome === 'answered'
                patch(botId, (m) => ({
                  ...m,
                  at: Date.now(),
                  pending: false,
                  traceId: d.trace_id,
                  outcome: d.outcome,
                  dataThrough: d.data_through,
                }))
                break
              }
            }
          },
          controller.signal,
        )
      } catch (e) {
        const err = e as Error
        patch(botId, (m) =>
          err.name === 'AbortError'
            ? { ...m, stopped: true }
            : {
                ...m,
                error:
                  err instanceof ChatHttpError && err.busy
                    ? busyMessage(err.message, err.retryAfter)
                    : err instanceof ChatHttpError
                      ? fromFilters
                        ? err.message
                        : `The assistant couldn't take that question (${err.message}).`
                      : 'The assistant is unreachable right now. Please try again in a moment.',
              },
        )
      } finally {
        patch(botId, (m) => ({ ...m, pending: false }))
        abortRef.current = null
        setBusy(false)
        if (!fromFilters) inputRef.current?.focus()
      }
      return answered
    },
    [busy, chatId, patch],
  )

  const send = useCallback(
    async (text: string) => {
      const question = text.trim().slice(0, MAX_CHARS)
      if (!question || busy) return
      setInput('')
      await run(question, { message: question })
    },
    [busy, run],
  )

  // Changed filters: a new turn of the conversation, so the answer they came from stays as it is.
  const applyFilters = useCallback(
    (before: FilterState | null, after: FilterState, options: FilterOptions) =>
      run(changeText(before, after, options), { filters: after }),
    [run],
  )

  // Filters without a question first. They need no AI quota.
  const [startState, setStartState] = useState<FilterState | null>(null)
  const [startFailed, setStartFailed] = useState(false)
  const openStart = () => {
    setStartFailed(false)
    loadOptions().then(
      (o) => setStartState(o.start),
      () => setStartFailed(true),
    )
  }

  // Leave the open chat: stop any answer in progress and save what's there first.
  const openChat = (id: string, next: ChatMessage[]) => {
    if (abortRef.current) {
      abortRef.current.abort()
      saveChat(
        chatId,
        messages.map((m) => (m.pending ? { ...m, pending: false, stopped: true } : m)),
      )
    }
    setCurrentChatId(id)
    setChatId(id)
    setMessages(next)
    setPanel(null)
    setStartState(null)
    setDrawerOpen(false)
    setInput('')
    inputRef.current?.focus()
  }

  const newChat = () => {
    if (messages.length === 0) {
      setDrawerOpen(false)
      inputRef.current?.focus()
      return
    }
    openChat(startNewChat(), [])
  }

  const selectChat = (id: string) => {
    if (id === chatId) {
      setDrawerOpen(false)
      return
    }
    openChat(id, loadChat(id))
  }

  const removeChat = (id: string) => {
    deleteChat(id)
    if (id === chatId) {
      abortRef.current?.abort()
      const fresh = startNewChat()
      setChatId(fresh)
      setMessages([])
      setPanel(null)
    }
    setChats(listChats())
  }

  const onKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault()
      void send(input)
    }
  }

  const empty = messages.length === 0

  return (
    <main id="main" className={`chat-page${panel ? ' with-panel' : ''}`}>
      <ChatSidebar
        chats={chats}
        currentId={chatId}
        open={drawerOpen}
        onSelect={selectChat}
        onNew={newChat}
        onDelete={removeChat}
        onClose={() => setDrawerOpen(false)}
      />

      <div className="chat-main">
        <div className="chat-toolbar">
          <button
            type="button"
            className="chat-menu-btn"
            aria-label="Show your chats"
            aria-expanded={drawerOpen}
            onClick={() => setDrawerOpen(true)}
          >
            <svg
              width="18"
              height="18"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              aria-hidden="true"
            >
              <path d="M4 6h16M4 12h16M4 18h16" />
            </svg>
            Chats
          </button>
        </div>

        {empty && (
          <PageHeader eyebrow={META.eyebrow} title={META.h1}>
            <p>
              Ask about reported crime in New York City since <strong>2006</strong>, or about the
              forecasts of reported complaint counts. Each answer shows the data and query behind
              it.
            </p>
            <div className="chat-examples">
              {suggestedQuestions(nyToday()).map((q) => (
                <button
                  key={q}
                  type="button"
                  className="chip chip-quiet"
                  onClick={() => void send(q)}
                >
                  {q}
                </button>
              ))}
            </div>
            {startState ? (
              <FilterBar
                filters={{ basis: 'start', state: startState }}
                busy={busy}
                startOpen
                onApply={applyFilters}
              />
            ) : (
              <p className="ask-filter-start">
                <button type="button" className="chip" onClick={openStart}>
                  Choose filters instead
                </button>
                {startFailed && <span role="alert">The filters can't be loaded right now.</span>}
              </p>
            )}
            <p className="page-header-note forecast-help">
              For the most precise forecast answer, specify one area, one crime type and exact
              dates. Here, per-crime forecasts for a precinct, council district or neighborhood
              include a daily likely range that targets 80% coverage (comparatively wide and
              experimental for neighborhoods); total-complaint, borough and citywide forecasts are
              point estimates only. Daily ranges cannot be added to create a weekly range.
            </p>
          </PageHeader>
        )}

        {quotaNotice && (
          <p className="chat-notice" role="status">
            {quotaNotice} Questions already answered today, like the examples, still answer
            instantly, and every dashboard works as usual.
          </p>
        )}

        <div className="chat-log" role="log" aria-live="polite" aria-busy={busy}>
          {messages.map((m) =>
            m.role === 'user' ? (
              <div key={m.id} className="msg msg-user">
                <p>{m.content}</p>
              </div>
            ) : (
              <AssistantMessage
                key={m.id}
                message={m}
                onExpand={setPanel}
                busy={busy}
                onApplyFilters={applyFilters}
                onFeedback={(id, value) => patch(id, (x) => ({ ...x, feedback: value }))}
              />
            ),
          )}
          <div ref={listEndRef} />
        </div>

        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault()
            void send(input)
          }}
        >
          <textarea
            ref={inputRef}
            value={input}
            onChange={(e) => setInput(e.target.value.slice(0, MAX_CHARS))}
            onKeyDown={onKeyDown}
            placeholder="Ask about crime in NYC…"
            rows={1}
            maxLength={MAX_CHARS}
            aria-label="Your question"
            aria-describedby="chat-scope-notice"
            autoFocus
          />
          {busy ? (
            <button type="button" className="send-btn" onClick={() => abortRef.current?.abort()}>
              Stop
            </button>
          ) : (
            <button type="submit" className="send-btn" disabled={!input.trim()}>
              Ask
            </button>
          )}
          {/* Temporary, until the chat's scope checks are live. It does not replace that fix.
              Inside the box, which stays on screen, so phones show it without scrolling. */}
          <p id="chat-scope-notice" className="chat-scope-notice">
            AI-generated answers may occasionally misinterpret geographic or location filters.
            Verify important figures using the underlying data and query details.
          </p>
        </form>
        <p className="chat-privacy">
          {input.length > MAX_CHARS * 0.8 && (
            <span>
              {input.length}/{MAX_CHARS} ·{' '}
            </span>
          )}
          Questions are logged, so skip personal info.
        </p>
      </div>

      {panel && <ChartPanel key={panel.id} message={panel} onClose={() => setPanel(null)} />}
    </main>
  )
}
