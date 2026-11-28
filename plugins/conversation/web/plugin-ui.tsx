import { MessagesSquare } from "lucide-react";
import { render, type PluginUiDefinition } from "@akashic/chat-ui-v1";
import "./plugin-ui.css";

interface ReferencedSession {
  sessionId: string;
  title: string;
}

// 与 session_reference.py 的 placeholder 公开的字段一一对应：{ sessions: [{ session_id, title }] }。
function readSessions(value: unknown): ReferencedSession[] | null {
  if (value === null || typeof value !== "object" || Array.isArray(value)) return null;
  const sessions = (value as { sessions?: unknown }).sessions;
  if (!Array.isArray(sessions) || sessions.length === 0) return null;
  const rows: ReferencedSession[] = [];
  for (const item of sessions) {
    if (item === null || typeof item !== "object") return null;
    const { session_id: sessionId, title } = item as Record<string, unknown>;
    if (typeof sessionId !== "string" || !sessionId || typeof title !== "string") return null;
    rows.push({ sessionId, title });
  }
  return rows;
}

const definition: PluginUiDefinition = {
  slots: {
    // 会话引用：只显示被引用会话的标题，正文由模型用 read_session 去读。
    "message.part": {
      accepts: (block) => block.kind === "session.reference" && readSessions(block.value) !== null,
      mount(host, context) {
        const sessions = readSessions(context.block.value);
        return sessions ? render(host, <div className="message-session-reference" aria-label="引用了会话">
          <MessagesSquare size={15} aria-hidden="true" />
          <span>引用 {sessions.length} 个会话：{sessions.map((item) => item.title || item.sessionId).join("、")}</span>
        </div>) : undefined;
      },
    },
  },
};
export default definition;
