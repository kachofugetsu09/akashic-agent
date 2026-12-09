declare module "@akashic/chat-app-v1" {
  export const mountConversationSurface: typeof import("../frontend/plugins/akashic_clients/chat/src/conversation-surface").mountConversationSurface;
  export type ConversationSurfaceState = import("../frontend/plugins/akashic_clients/chat/src/conversation-surface").ConversationSurfaceState;
  export type TimelineMessage = import("../frontend/plugins/akashic_clients/chat/src/message-timeline").TimelineMessage;
}
