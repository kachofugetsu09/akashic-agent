declare module "@akashic/chat-app-v1" {
  export const ensureStylesheet: typeof import("../frontend/plugins/akashic_clients/chat/src/mount").ensureStylesheet;
  export const mountConversationSurface: typeof import("../frontend/plugins/akashic_clients/chat/src/conversation-surface").mountConversationSurface;
  export type ConversationSurfaceState = import("../frontend/plugins/akashic_clients/chat/src/conversation-surface").ConversationSurfaceState;
  export type SurfaceTurnAnchor = import("../frontend/plugins/akashic_clients/chat/src/conversation-surface").SurfaceTurnAnchor;
  export type SurfaceSuggestProvider = import("../frontend/plugins/akashic_clients/chat/src/composer-suggest").SurfaceSuggestProvider;
  export type TimelineMessage = import("../frontend/plugins/akashic_clients/chat/src/message-timeline").TimelineMessage;
  export const ModelCapsulePicker: typeof import("../frontend/plugins/akashic_clients/chat/src/model-capsule-picker").ModelCapsulePicker;
  export const ModelPickerBody: typeof import("../frontend/plugins/akashic_clients/chat/src/model-capsule-picker").ModelPickerBody;
  export const EFFORT_LABELS: typeof import("../frontend/plugins/akashic_clients/chat/src/model-capsule-picker").EFFORT_LABELS;
  export const compatibleEffort: typeof import("../frontend/plugins/akashic_clients/chat/src/model-capsule-picker").compatibleEffort;
  export type ChatModelRuntime = import("../frontend/plugins/akashic_clients/chat/src/model-capsule-picker").ChatModelRuntime;
  export type ModelCapsulePickerProps = import("../frontend/plugins/akashic_clients/chat/src/model-capsule-picker").ModelCapsulePickerProps;
  export type ModelPickerBodyProps = import("../frontend/plugins/akashic_clients/chat/src/model-capsule-picker").ModelPickerBodyProps;
}
