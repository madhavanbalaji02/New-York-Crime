import { useState } from 'react'
import type { ChatSummary } from '../../chat/storage'

// Past chats, newest first (like Claude's sidebar). On wide screens it sits beside the chat;
// on narrow screens, or while a result panel is open, it is a drawer opened from the menu
// button. Deleting asks once, inline, since a deleted chat can't be brought back.

function TrashIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M3 6h18M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2m3 0v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6" />
    </svg>
  )
}

interface Props {
  chats: ChatSummary[]
  currentId: string
  open: boolean
  onSelect: (id: string) => void
  onNew: () => void
  onDelete: (id: string) => void
  onClose: () => void
}

export function ChatSidebar({ chats, currentId, open, onSelect, onNew, onDelete, onClose }: Props) {
  const [confirming, setConfirming] = useState<string | null>(null)

  return (
    <>
      {open && <div className="chat-drawer-backdrop" onClick={onClose} aria-hidden="true" />}
      <aside className={`chat-sidebar${open ? ' open' : ''}`} aria-label="Your chats">
        <button type="button" className="new-chat-btn" onClick={onNew}>
          <span aria-hidden="true">+</span> New chat
        </button>

        <h2 className="chat-sidebar-heading">Recent</h2>
        {chats.length === 0 ? (
          <p className="chat-sidebar-empty">Your chats will appear here.</p>
        ) : (
          <ul className="chat-list">
            {chats.map((c) => (
              <li key={c.id} className={c.id === currentId ? 'current' : undefined}>
                {confirming === c.id ? (
                  <div className="chat-confirm" role="group" aria-label={`Delete "${c.title}"?`}>
                    <span>Delete this chat?</span>
                    <button
                      type="button"
                      className="link-btn danger"
                      onClick={() => {
                        setConfirming(null)
                        onDelete(c.id)
                      }}
                    >
                      Delete
                    </button>
                    <button type="button" className="link-btn" onClick={() => setConfirming(null)}>
                      Cancel
                    </button>
                  </div>
                ) : (
                  <>
                    <button
                      type="button"
                      className="chat-item"
                      title={c.title}
                      aria-current={c.id === currentId ? 'true' : undefined}
                      onClick={() => onSelect(c.id)}
                    >
                      {c.title}
                    </button>
                    <button
                      type="button"
                      className="chat-delete"
                      aria-label={`Delete "${c.title}"`}
                      title="Delete chat"
                      onClick={() => setConfirming(c.id)}
                    >
                      <TrashIcon />
                    </button>
                  </>
                )}
              </li>
            ))}
          </ul>
        )}

        <p className="chat-sidebar-note">Chats stay in this browser for 24 hours after the last message.</p>
      </aside>
    </>
  )
}
