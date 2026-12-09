import type { ToolIconSpec, ToolTaskSummary } from "@akashic/chat-ui-v1";
import type { FileUIPart } from "ai";
import type { SentAttachmentItem } from "./attachment-card";

export type ChatRole = "user" | "assistant";

export interface ThinkingBlock {
  kind: "thinking";
  content: string;
}

export interface ToolBlock {
  kind: "tool";
  callId: string;
  name: string;
  /** 注册该工具的插件；只有它能接手结果展示，归档里的调用没有。 */
  owner?: string;
  /** 后端注册声明的展示图标（语义名或受限单色矢量）。 */
  icon?: ToolIconSpec;
  /** 后端注册声明的动作短语（例如"读取文件"）；没有时显示工具名。 */
  label?: string;
  /** 外部对话面或插件预映射的委派任务摘要；命中时共用宿主原生任务卡。 */
  taskSummary?: ToolTaskSummary;
  status: "input-available" | "output-available" | "output-error" | "output-unknown";
  input: unknown;
  output: unknown;
  errorText: string | undefined;
  durationMs?: number;
  /** 结果附带的图片（截图、读图）；与文字结果一起在调用卡片里展示。 */
  attachments?: SentAttachmentItem[];
}

export type AgentBlock = ThinkingBlock | ToolBlock | { kind: "text"; content: string };

export type MessageAttachment = FileUIPart & {
  id: string;
  path?: string;
  sizeBytes?: number;
};

export interface ChatMessage {
  id: string;
  role: ChatRole;
  content: string;
  attachments?: MessageAttachment[];
  blocks: AgentBlock[];
  streaming?: boolean;
  interrupted?: boolean;
  startedAt?: number;
  durationMs?: number;
  createdAt?: string;
  canonical?: boolean;
  /** 本地发送中的消息：sending 等待服务端确认，retrying 正在换连接重发；确认后移除。 */
  delivery?: "sending" | "retrying";
  controlTurnId?: string;
  /** 本地乐观消息随附的输入部件（插件经输入卡附带，例如会话引用）；确认前经 message.part 插槽显示，服务端时间线回来后以 part 为准。 */
  parts?: readonly { kind: string; value: unknown }[];
  reply?: {
    messageId: string;
    role: ChatRole;
    preview: string;
  };
}
