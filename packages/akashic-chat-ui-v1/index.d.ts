import type { ComponentType, ReactNode } from "react";

/** 聊天宿主提供的插槽；插件只在目录声明过的插槽里挂载。 */
export type PluginUiSlotName =
  | "turn.before_reasoning"
  | "turn.after_answer"
  | "message.actions"
  | "message.meta"
  | "drawer.panel"
  | "tool.icon"
  | "tool.result"
  | "tool.summary"
  | "message.attachment"
  | "message.part"
  | "chat.notice"
  | "header.end"
  | "header.meta"
  | "composer.toolbar"
  | "composer.status"
  | "composer.suggest"
  | "scope.fields"
  | "scope.badge"
  | "scope.meta"
  | "navigation.groups"
  | "navigation.destinations"
  | "sidebar.panels";

/** 宿主挂载插件元素的插槽；其余为数据源或能力提供方，由宿主外框统一调度与隔离。 */
export type PluginUiMountSlotName = Exclude<PluginUiSlotName,
  "composer.suggest" | "tool.icon" | "tool.summary" | "scope.meta" | "navigation.groups" | "navigation.destinations" | "sidebar.panels">;

export type WorkbenchIntentStatus = "handled" | "unhandled" | "invalid" | "failed";

export interface PluginUiQueryOptions {
  cache?: "none" | "memory" | "immutable";
}

/** 每次挂载都有的宿主能力，与插槽无关。 */
export interface PluginUiHostContext {
  /** 挂载内的事实失效提示；不改变挂载身份。 */
  onInvalidate(callback: () => void): () => void;
  /** 异步展示失败时交还宿主降级内容；不改变消息。 */
  reportError(message: string): void;
  /**
   * 页面重新可见时回调：切回标签页、窗口重新获得焦点、外层页面重新显示聊天。
   * 插件据此重读可能在别处改过的数据，不必自己监听窗口事件。返回取消订阅。
   */
  onShown(callback: () => void): () => void;
  capabilities: {
    queryCacheModes?: readonly ("none" | "memory" | "immutable")[];
  };
  /**
   * 本插件后端 follow 推送的当前会话状态：先回放最近一帧，之后每帧回调；
   * null 表示旧状态已失效（断线、插件换代），插件应丢弃它。返回取消订阅。
   */
  subscribe(callback: (value: Record<string, unknown> | null) => void): () => void;
  /** 只查询本插件注册的方法；宿主不替插件选择其他插件。 */
  query(method: string, payload?: Record<string, unknown>, options?: PluginUiQueryOptions): Promise<Record<string, unknown>>;
  /**
   * 在右侧工具区打开：只在点击或键盘激活的处理函数里调用；没有接受者时得到 unhandled，插件回到自己的原有行为。
   * accepts 的结果会随宿主广播变化，变化时经 onInvalidate 通知，插件在回调里重新判断是否显示入口。
   */
  workbench: {
    accepts(name: string): boolean;
    open(name: string, payload: unknown): Promise<WorkbenchIntentStatus>;
  };
  /**
   * 让用户在当前会话里框一段连续消息：宿主接管顶栏与输入区，点选或拖把手调整范围。
   * 只在点击或键盘激活的处理函数里调用；取消、切走会话或当前没有会话时得到 null。
   */
  selectMessages(request: MessageSelectionRequest): Promise<MessageSelection | null>;
}

/** 消息选择模式的文案与初始范围。 */
export interface MessageSelectionRequest {
  /** 顶栏标题，例如「截图」。 */
  title: string;
  /** 底栏主按钮，例如「预览」。 */
  confirmLabel: string;
  /** around：框住这条消息所在的一轮（它前面最近的一次提问到它）；from/to：恢复上次的范围。 */
  initial?: { around: string } | { from: string; to: string };
}

/** 用户确认的范围；messageIds 按显示顺序。 */
export interface MessageSelection {
  messageIds: readonly string[];
  /**
   * 按范围排一份只读副本：沿用聊天样式、去掉操作按钮与插件挂载，挂在页面外，宽度固定。
   * process 为 false 时去掉思考与工具过程；time 为 false 时去掉时间。用完调用 release。
   * 所选消息已不在当前会话视图里（切走会话、被删除）时抛出错误，不返回缺条的副本。
   */
  stage(options: { width: number; process: boolean; time: boolean }): MessageSelectionStage;
}

export interface MessageSelectionStage {
  /** 副本根元素；每条消息是它的一个直接子元素，插件可以追加自己的页眉页脚。 */
  element: HTMLElement;
  release(): void;
}

/**
 * 每个挂载插槽里宿主保证提供的事实：字段在这里写成必需的，插件就不必再自己检查。
 * 新增插槽时在这里登记它的事实，宿主的挂载点按同一份类型传值。
 */
export interface PluginUiSlotFacts {
  /** 一轮回答开始前；source 是这轮输入所在的会话来源。 */
  "turn.before_reasoning": { sessionId: string; messageId: string; block: { source: string } };
  /** 完整回答之后。 */
  "turn.after_answer": { sessionId: string; messageId: string };
  /**
   * 完整回答的操作菜单：插件不渲染界面，只经 menu.publish 登记菜单项。
   * 宿主把它们排进右键菜单和「⋯」菜单（回复、复制之后），不画常驻按钮。
   */
  "message.actions": { sessionId: string; messageId: string; menu: MessageMenuControls };
  /**
   * 完整回答的信息：插件不渲染界面，只经 meta.publish 登记信息项。
   * 宿主决定放进时间后面那行小字，还是只放进点开小字后的明细。
   */
  "message.meta": { sessionId: string; messageId: string; meta: MessageMetaControls };
  /** 本插件注册的工具的一次结果；只交给工具 owner。 */
  "tool.result": { block: ToolResultFacts };
  /** 消息里的一个附件；插件按文件名、媒体类型在 accepts 里认领。 */
  "message.attachment": { sessionId: string; messageId: string; block: MessageAttachmentFacts };
  /** 消息里一个 owner 部件（插件经 message.display 公开的内部内容，例如压缩边界）；插件按 kind 在 accepts 里认领。 */
  "message.part": { sessionId: string; messageId: string; block: MessagePartFacts };
  /** 输入框上方的通知；还没有会话时 sessionId 为空。 */
  "chat.notice": { sessionId?: string };
  "header.end": { sessionId: string };
  /** 标题下的说明行：插件不渲染界面，只经 meta.publish 登记说明项，摆放与收起都由宿主负责。 */
  "header.meta": { sessionId: string; meta: HeaderMetaControls };
  /** 输入框工具位；新会话还没有 sessionId。 */
  "composer.toolbar": { sessionId?: string; composer: ComposerControls };
  "composer.status": { sessionId: string };
  /** 会话导航下的插件面板；没有会话时不挂载。 */
  "drawer.panel": { sessionId: string };
  /** 新建某个维度取值的表单里的附加设置；取值尚未产生。 */
  "scope.fields": { scope: { dimension: string }; fields: ScopeFieldControls };
  /** 跟在某个取值名字后面，位于可点击的行里，只放不可交互的短文字。 */
  "scope.badge": { scope: { dimension: string; value: string } };
}

/** 某个挂载插槽的完整上下文；不带参数时是所有插槽上下文的联合，按 slot 收窄。 */
export type PluginUiContext<S extends PluginUiMountSlotName = PluginUiMountSlotName> = {
  [K in S]: PluginUiHostContext & { slot: K } & PluginUiSlotFacts[K];
}[S];

/** 插槽交给 accepts 判断的数据；没有 block 的插槽为 undefined。 */
export type PluginUiSlotBlock<S extends PluginUiMountSlotName> = PluginUiSlotFacts[S] extends { block: infer B } ? B : undefined;

/** 侧栏分组区里的挂载（分区提示）：所属维度与宿主导航能力。 */
export interface PluginUiNavigationContext extends PluginUiHostContext {
  slot: "navigation.groups";
  scope: { dimension: string };
  navigation: NavigationControls;
}

/** 分组对话框表单里的挂载；从某个分组的菜单打开时 scope 带上该分组的取值。 */
export interface PluginUiNavigationFormContext extends PluginUiHostContext {
  slot: "navigation.groups";
  scope: { dimension: string; value?: string };
  form: NavigationFormControls;
}

/** 侧栏分组的一项：会话维度的一个取值，例如一个项目。 */
export interface NavigationGroup {
  id: string;
  label: string;
  /** 悬停时的补充说明，例如固定目录。 */
  detail?: string;
  /** 可选图标标识（由业务插件结合图标服务渲染）；省略时由默认文件夹兜底。 */
  icon?: string;
  /** 可选图标语义色（pine / blue / ochre / plum / teal / cinnabar）；省略时随墨色。 */
  color?: string;
}

/** 分组新建或分组动作的对话框：宿主给外框、标题与按钮，插件在表单区挂自己的内容。 */
export interface NavigationForm {
  title: string;
  /** 提交按钮文字；没有时对话框只读，只有关闭按钮。 */
  submitLabel?: string;
  mount(host: HTMLElement, context: PluginUiNavigationFormContext): void | (() => void);
}

/** 分组区顶部的提示。 */
export interface NavigationNotice {
  mount(host: HTMLElement, context: PluginUiNavigationContext): void | (() => void);
}

/** 对话框表单的宿主能力。 */
export interface NavigationFormControls {
  /**
   * 登记提交：宿主按钮调用，抛错时表单保持打开并显示原因。
   * 新建时 extensions() 给出 scope.fields 插件填好的附加设置（按命名空间），随创建请求一起交给维度 owner，
   * 由它与主记录同一事务提交；返回新分组 id，宿主随即在其中开始新对话。
   */
  onSubmit(submit: (extensions: () => ScopeFieldValues) => Promise<string | void>): () => void;
  /** 提交按钮是否可用，例如名称为空时不可用。 */
  setReady(ready: boolean): void;
  /** 正在提交；变化时经 onInvalidate 通知。 */
  busy(): boolean;
  close(): void;
}

/** 分组区的宿主导航能力。 */
export interface NavigationControls {
  /** 重读本插件的分组。 */
  reload(): void;
  /** 在这个分组里开始新对话。 */
  startChat(groupId: string): void;
}

/**
 * 侧栏分组的数据源：会话按 dimension 维度归类，分组 id 即维度取值。
 * 分组行、展开、置顶、搜索、键盘与“新建对话”都由宿主负责，插件只给数据、表单与提示。
 */
/** 分组行菜单里的一项动作。 */
export interface NavigationGroupAction {
  label: string;
  form: NavigationForm;
  /** 可选语义图标（由宿主映射）；省略时使用通用设置图标。 */
  icon?: "sliders" | "sparkles" | "folder";
}

export interface NavigationGroupsProvider {
  dimension: string;
  /** 分区标题，例如“项目”。 */
  label: string;
  /** 目录变化、提交表单或插件请求时重读；只经 query 访问本插件。 */
  load(context: Pick<PluginUiHostContext, "query">): Promise<readonly NavigationGroup[]>;
  create?: NavigationForm;
  /** 分组行菜单里的额外动作，每项打开一个对话框。 */
  actions?(group: NavigationGroup): readonly NavigationGroupAction[];
  /** 分区顶部的提示，例如未确认的新建请求；没有内容时插件不渲染任何东西。 */
  notice?: NavigationNotice;
}

/** 侧栏目的地：一个固定指向某段对话的入口，例如侧栏顶部的“Akashic”。 */
export interface NavigationDestination {
  /** 指向的会话；省略时点它开始新对话，首条消息建出的会话经 adopt 交回插件。 */
  sessionId?: string;
  label: string;
  /** 最近一句，由插件读出并写好（例如“你：…”）；没有时显示 hint。 */
  preview?: string;
  /** 还没有对话时的一句提示。 */
  hint?: string;
}

/** 目的地插槽的宿主能力。 */
export interface DestinationControls {
  /** 重读本插件的目的地。 */
  reload(): void;
  /** 打开这段会话；省略时开始新对话，首条消息后经 adopt 交回插件。 */
  open(sessionId?: string): void;
  /** 打开本插件的一个对话框；宿主给外框、标题与关闭按钮，关闭后重读目的地。 */
  openForm(form: DestinationForm): void;
}

/** 目的地提示（没有目的地时品牌行下的一块）里的挂载。 */
export interface PluginUiDestinationContext extends PluginUiHostContext {
  slot: "navigation.destinations";
  destination: DestinationControls;
}

/** 目的地对话框里的挂载；close() 关闭对话框并重读目的地。 */
export interface PluginUiDestinationFormContext extends PluginUiDestinationContext {
  close(): void;
}

export interface DestinationForm {
  title: string;
  mount(host: HTMLElement, context: PluginUiDestinationFormContext): void | (() => void);
}

/** 会话行菜单里由目的地插件提供的一项，例如“放到侧栏顶部”；完成后宿主重读目的地。 */
export interface DestinationSessionAction {
  label: string;
  run(context: Pick<PluginUiHostContext, "query">): Promise<void>;
}

/**
 * 侧栏目的地的数据源。placement 为 identity 时宿主把品牌行渲染成这段对话的联系人行：
 * 名字、最近一句、时间与运行/未读标记；被指向的会话不再在其它分区重复，搜索不收窄它。
 * 只认目录里第一个 identity 数据源；行、菜单、对话框、键盘都由宿主负责，插件只给数据、提示与表单。
 */
export interface NavigationDestinationsProvider {
  placement: "identity";
  /** 目录变化、提交表单、指向的会话有新消息时重读；null 表示还没有目的地。 */
  load(context: Pick<PluginUiHostContext, "query">): Promise<NavigationDestination | null>;
  /** 从目的地开始的新对话发出首条消息时，宿主把新会话 ID 交回插件。 */
  adopt?(context: Pick<PluginUiHostContext, "query">, sessionId: string): Promise<void>;
  /** 没有目的地时品牌行下面的提示，例如第一次的引导；不想显示时插件不渲染任何东西。 */
  notice?: { mount(host: HTMLElement, context: PluginUiDestinationContext): void | (() => void) };
  /** 联系人行菜单里的动作，每项打开一个对话框。 */
  actions?: readonly { label: string; form: DestinationForm }[];
  /** 普通会话行菜单里的动作。 */
  sessionActions?(session: { id: string; title: string }): readonly DestinationSessionAction[];
}

/** 侧栏面板菜单行的短值；alert 时宿主在启动器（手机上还有导航按钮）挂一个提醒点。 */
export interface SidebarPanelStatus {
  text: string;
  alert?: boolean;
}

/** 面板外框的宿主能力：插件只决定内容，摆放、焦点、Esc 与手机抽屉由宿主负责。 */
export interface SidebarPanelControls {
  /** compact 是启动器旁的小浮层（手机为中档抽屉），expanded 是大面板（手机为高档抽屉）；变化时经 onInvalidate 通知。 */
  size(): "compact" | "expanded";
  setSize(size: "compact" | "expanded"): void;
  /** 手机底部抽屉里：宽度按屏幕、热区至少 44px。 */
  sheet: boolean;
  close(): void;
}

/** 侧栏面板的挂载：当前会话（新会话时为空）与外框能力。 */
export interface PluginUiSidebarPanelContext extends PluginUiHostContext {
  slot: "sidebar.panels";
  sessionId?: string;
  panel: SidebarPanelControls;
}

/**
 * 侧栏顶部启动器里的一个面板：插件越多菜单越长，侧栏不多占位置。
 * 菜单、筛选、浮层、展开与手机抽屉都由宿主负责，插件只给名字、图标、短值和面板内容。
 */
export interface SidebarPanelProvider {
  label: string;
  /** 16px 线性图标的 SVG 源码，描边用 currentColor。 */
  iconSvg: string;
  /** 切换会话、一轮回答结束、页面重新可见与面板关闭后重读；没有短值时返回 null。 */
  status?(context: Pick<PluginUiHostContext, "query"> & { sessionId?: string }): Promise<SidebarPanelStatus | null>;
  mount(host: HTMLElement, context: PluginUiSidebarPanelContext): void | (() => void);
}

/**
 * 聊天宿主公开的 DOM 约定，插件样式与脚本可以依赖，宿主保证语义稳定：
 * - `data-chat-width`：聊天根上已满足的 max-width 断点列表，按 `[data-chat-width~="820"]` 匹配；聊天根也用它定位。
 * - `data-chat-wide` / `data-chat-low` / `data-chat-short` / `data-chat-touch`：聊天根上的宽屏、矮视口、矮触屏、触控为主。
 * - `data-chat-modal`：聊天打开的锁页面模态层（ADR 0126），外壳隐藏聊天前先保留它。
 * - `data-chat-raise-composer`：挂在输入区里弹层的根上；窄屏铺满时宿主把输入区抬到浮动标题条之上。
 * - `data-akashic-private`：用户隐私所在，截屏打码一类插件只认这个标记（宿主与插件给自己输出的元素打）：
 *   `title` 是用户事物的名称（会话、分组、引用标题），可换成骨架条；`content` 是这个元素本身承载的内容，可模糊；
 *   `container` 表示它的子元素是内容（子元素里另带标记的按子元素自己的标记处理），容器外观保持清晰；
 *   `region` 不模糊，只表示里面的 title / data-tip 提示同样是隐私。带标记子树里的提示都按隐私处理。
 */
export type ChatDomAttribute =
  | "data-chat-width" | "data-chat-wide" | "data-chat-low" | "data-chat-short" | "data-chat-touch"
  | "data-chat-modal" | "data-chat-raise-composer" | "data-akashic-private";

/** `data-akashic-private` 的取值。 */
export type ChatPrivateKind = "title" | "content" | "container" | "region";

/**
 * 顶栏说明行的一项。宿主按 scope 与 parent 建树、子项状态冒泡到父项，空间不够时沿树收起：
 * 先缩短「在哪」的路径，再把本会话的顶层项收进 +N，需要注意的最后才合并；会话信息面板列出整棵树。
 */
export interface HeaderMetaItem {
  /** 本插件内唯一。 */
  id: string;
  /** project 是「在哪」（目录、分支），session 是本会话在做的事，account 是账号级状态。 */
  // boundary-ok: "project" 是宿主定义的范围名，不是 projects 插件的名字
  scope: "project" | "session" | "account";
  /** 挂在哪一项下面：本插件的 id，或另一插件的 `插件名/id`；找不到时挂回所在范围的根。 */
  parent?: string;
  /** alert 需要注意，live 进行中，info 常态；父项显示子树里最紧急的一档。 */
  tone: "alert" | "live" | "info";
  /** 面板里这一行的名称。 */
  label: string;
  /** 说明行里的短文字；不给时只出现在会话信息面板里。 */
  text?: string;
  /** 面板行右侧的值。 */
  value?: string;
  /** 16px 线性图标的 SVG 源码，描边用 currentColor。 */
  iconSvg?: string;
  /** project 范围里属于位置路径的一段（项目 › 目录 › 分支）。 */
  path?: boolean;
  /** 同一档里的先后，越大越靠前，默认 0。 */
  weight?: number;
  /** 在面板里展开这一项时挂载的详细内容；返回清理函数。 */
  detail?(host: HTMLElement): void | (() => void);
}

/** 说明行的宿主能力：挂载卸载或切换会话时宿主自动撤回本插件的说明项。 */
export interface MessageMetaItem {
  /** 本插件内唯一。 */
  id: string;
  /** 明细里这一行的名称，例如「输出」。 */
  label: string;
  /** 明细里的精确值，例如「5,438 tokens」。 */
  value: string;
  /** 小字里的短文字，例如「5.4k tokens」；不给时只出现在明细里。 */
  text?: string;
  /** alert 是异常（已中断、超出预算）：直接露在小字里，用警示色。 */
  tone?: "info" | "alert";
}

export interface MessageMetaControls {
  /** 替换本插件在这条回答上的全部信息项；传 [] 撤回。 */
  publish(items: readonly MessageMetaItem[]): void;
}

export interface MessageMenuItem {
  /** 本插件内唯一；也用作打点名。 */
  id: string;
  /** 菜单里的文字。 */
  label: string;
  /** 16px 线性图标的 SVG 源码，描边用 currentColor。 */
  iconSvg?: string;
  /** 用户选中时调用；处在点击或按键的处理函数里，可以调用 selectMessages、workbench.open。 */
  run(): void;
}

export interface MessageMenuControls {
  /** 替换本插件在这条回答上的全部菜单项；传 [] 撤回。 */
  publish(items: readonly MessageMenuItem[]): void;
}

export interface HeaderMetaControls {
  /** 替换本插件当前的全部说明项；传 [] 撤回。 */
  publish(items: readonly HeaderMetaItem[]): void;
  /** 收起会话信息面板，例如详细内容里的操作已经完成。 */
  closePanel(): void;
}

/** 新建表单的附加设置：命名空间 → 选项取值，对应 `self` 命令行上的 `--<命名空间>.<选项>`。 */
export type ScopeFieldValues = Record<string, Record<string, string | number | boolean>>;

/** 新建表单里的附加设置：插件只登记取值，不自己写入；维度 owner 随创建一起原子提交。 */
export interface ScopeFieldControls {
  /** 登记本挂载在 namespace 下的取值读取；提交时读一次。同一命名空间只能登记一个，返回取消登记。 */
  contribute(namespace: string, read: () => Record<string, string | number | boolean>): () => void;
  /** 表单正在提交；变化时经 onInvalidate 通知。 */
  busy(): boolean;
}

/** 插件随下一条消息附带的片段；后端由声明了 `input_part_key(kind)` 的 owner 校验，没有 owner 的 kind 会被拒收。 */
export interface ComposerInputPart {
  kind: string;
  value: unknown;
}

/** 输入框工具位的宿主能力：挂载卸载时宿主自动撤回片段与阻止原因。 */
export interface ComposerControls {
  /** 正在生成回复；变化时经 onInvalidate 通知。 */
  busy(): boolean;
  /** 替换本挂载要附带的片段；传 [] 撤回。 */
  contribute(parts: readonly ComposerInputPart[]): void;
  /** 阻止发送并说明原因（宿主显示在输入框下方并作为发送失败的提示）；null 解除。 */
  block(reason: string | null): void;
  /** 服务端确认收到一条消息后回调。 */
  onSent(callback: () => void): () => void;
}

/** message.part 插槽的 block：部件类型与 owner 公开的值；standalone 表示整条消息只有它，单独成一行。 */
export interface MessagePartFacts {
  kind: string;
  value: unknown;
  standalone: boolean;
}

/**
 * tool.result 插槽的 block：一次调用的名称、参数和已解析的结果值。
 * 宿主只把它交给注册该工具的插件；accepts 返回 false 时退回通用数据展示。
 */
export interface ToolResultFacts {
  name: string;
  arguments: unknown;
  value: unknown;
  error: boolean;
}

/** tool.summary 插槽交给 describe 的一次调用：状态由宿主按回执给出，value 是已解析的结果（还没有回执时为 undefined）。 */
export interface ToolSummaryFacts {
  name: string;
  arguments: unknown;
  status: "running" | "done" | "error" | "unknown";
  value: unknown;
}

/**
 * 一次调用委派出去的独立任务（例如子任务）：宿主把它画成任务卡，同一段过程里连续的任务收成一组，
 * 悬停或键盘聚焦时浮出详情；行、展开、浮卡、键盘与读屏都由宿主负责，插件只给文字。
 */
export interface ToolTaskSummary {
  kind: "task";
  /** 任务名，一行。 */
  title: string;
  /** 短标签，例如“后台”“只读”。 */
  tags?: readonly string[];
  /** 安静的一行说明，例如模型与思考强度。 */
  detail?: string;
  /** 任务的工作目录，只在浮卡里显示。 */
  cwd?: string;
  /** 进度或结果的一行预览；不给时宿主按状态给默认文字。 */
  preview?: string;
  /** 调用状态之外的任务状态，例如已转入后台；不给时按调用状态显示。 */
  state?: { label: string; tone: "live" | "done" | "error" | "idle" };
}

/** 工具调用在时间线上的摘要：只问注册该工具的插件；返回 null 或插件未加载时用通用工具行。须是同步的纯函数。 */
export interface ToolSummaryProvider {
  describe(block: ToolSummaryFacts): ToolTaskSummary | null;
}

/** 规范化的工具图标声明：Lucide 语义名或受限单色矢量几何。 */
export type ToolIconSpec =
  | { kind: "lucide"; name: string }
  | { kind: "svg"; viewBox: string; nodes: readonly { tag: string; attrs: Record<string, string> }[] };

export interface ToolIconFacts {
  name: string;
  arguments: unknown;
}

/** 工具图标数据源：按调用参数同步返回图标名或矢量描述；返回 null/undefined 时退回后端静态声明。须是同步纯函数。 */
export interface ToolIconProvider {
  resolve(block: ToolIconFacts): string | ToolIconSpec | null | undefined;
}

/** message.attachment 插槽的 block：附件的不可变描述，以及它所在消息的出处。 */
export interface MessageAttachmentFacts {
  artifact_id: string;
  kind: "file" | "image";
  filename: string | null;
  media_type: string | null;
  size_bytes: number;
  sha256: string;
  origin: {
    kind: "input" | "output" | "tool_result" | "control";
    author: string;
    /** 附件来自工具结果时的工具名。 */
    tool: string | null;
    /** 附件所在消息的时间（ISO 8601）。 */
    at: string;
  };
}

export interface PluginUiRenderer<S extends PluginUiMountSlotName = PluginUiMountSlotName> {
  /** 同一插槽里多个插件的先后：按 order 升序（默认 0），相同时按目录顺序。 */
  order?: number;
  accepts?(block: PluginUiSlotBlock<S>): boolean;
  prefetch?(context: PluginUiContext<S>): Promise<void>;
  mount(host: HTMLElement, context: PluginUiContext<S>): void | (() => void);
}

/** 输入框建议的一项：选中后写入 `${prefix}${token} `；发出的消息里同样写法显示为提及。 */
export interface ComposerSuggestion {
  token: string;
  label: string;
  description: string;
  /** 有值时照样列出但不能选，显示这个原因。 */
  unavailable?: string;
  /** 同名项并存时用来区分的来源。 */
  badge?: string;
}

/** 输入框建议的数据源：触发、菜单、键盘、IME、无障碍与气泡里的提及显示都由宿主负责。 */
export interface ComposerSuggestProvider {
  /** 菜单分组标题。 */
  label: string;
  /** 行首或空白后输入这些符号时打开菜单。 */
  sigils: readonly ("/" | "@")[];
  /** 写入草稿、识别提及用的前缀；与插件后端识别的写法一致。 */
  prefix: "/" | "@";
  /** 完整名称输入后仍展示用法提示；省略时按完整提及关闭菜单。 */
  keepOpenOnMatch?: boolean;
  /** 没有任何条目时的说明。 */
  empty: string;
  /** 每次打开菜单重新读取；只经 query 访问本插件。 */
  load(context: Pick<PluginUiHostContext, "query">): Promise<readonly ComposerSuggestion[]>;
}

/** 针对某个 scope 的一条结构化元信息，由宿主统一排入悬停卡与简洁标签。 */
export interface ScopeMetaItem {
  /** 在本插件内稳定的条目 ID。 */
  id: string;
  /** 主标签，例如“独立记忆”“共享全局记忆”。 */
  label: string;
  /** 补充说明，仅在悬停卡展示。 */
  description?: string;
  /** 语义状态点色；省略时为中性墨色。 */
  tone?: "success" | "primary" | "warning" | "muted";
  /** 简洁场景（如新会话分组选择器）是否显式展示短标签；默认 false。 */
  inline?: boolean;
}

/** scope.meta 数据源：按 (dimension, value) 批量返回结构化元信息，key 为 `${dimension}:${value}`。 */
export interface ScopeMetaProvider {
  /** 可选：从插件本地缓存同步读取首帧快照，缺失返回 undefined。 */
  peek?(scope: { dimension: string; value: string }): readonly ScopeMetaItem[] | undefined;
  /** 批量加载（宿主自动按每批 ≤ 100 项分片与去重）。 */
  load(
    scopes: readonly { dimension: string; value: string }[],
    context: Pick<PluginUiHostContext, "query">,
  ): Promise<Record<string, readonly ScopeMetaItem[]>>;
}

/** 图标提供方渲染单枚图标时的 props：颜色由宿主通过外层 currentColor 传递。 */
export interface IconRenderProps {
  name: string;
  size?: number;
  trigger?: "hover" | "parent" | "none";
  className?: string;
}

/** 图标提供方渲染选图标区域时的 props：颜色与色板由宿主外框持有。 */
export interface IconPickerViewProps {
  value: string | null;
  disabled?: boolean;
  onChange(icon: string | null): void;
}

/** icon.provider 能力定义：只负责图标渲染与可选的浏览选择界面，与分组业务与主题色板解耦。 */
export interface IconProvider {
  /** 提供方稳定标识。 */
  id: string;
  /** 可读名称，例如 "Kubai 线性图标"。 */
  label: string;
  /** 渲染单枚图标的 React 组件（由宿主包在局部 ErrorBoundary + Suspense 内渲染）。 */
  Icon: ComponentType<IconRenderProps>;
  /** 可选：浏览与选择图标的 React 组件。 */
  Picker?: ComponentType<IconPickerViewProps>;
}

/** 带来源插件身份的 scope.meta 条目，供自定义浮卡按 (owner, item.id) 精确去重与覆盖选择。 */
export interface ScopeMetaRecord {
  readonly owner: string;
  readonly key: string;
  readonly item: ScopeMetaItem;
}

/** 分组行自包含视图扩展：插件可接管行内图标与悬停浮卡内容，宿主继续拥有导航投影、搜索、焦点与 120Hz 开合外框。
 * 浮卡内容可用 navigation.css 公开的 group-hover-card__* 类与宿主外观一致。 */
export interface NavigationGroupView {
  renderLeading?: (props: {
    group: NavigationGroup;
    /** 分组是否展开：行尾没有折叠箭头，默认文件夹图标可据此画成打开的样子。 */
    open?: boolean;
  }) => ReactNode;
  renderHoverCard?: (props: {
    group: NavigationGroup;
    meta: readonly ScopeMetaItem[];
    metaRecords: readonly ScopeMetaRecord[];
    hasActions: boolean;
  }) => ReactNode;
}

export type ChatKernelDisposer = () => void;

export interface ChatServiceRecord<T = unknown> {
  readonly ownerId: string;
  readonly ownerRevision: string;
  readonly value: T;
}

export interface ChatSlotContribution<TProps = unknown> {
  readonly id: string;
  readonly order?: number;
  /** 可选：声明替代同 owner 的某条 scope.meta item.id（仅允许替代本贡献 owner 自己的条目）。 */
  readonly replacesMetaId?: string;
  render(props: TProps): ReactNode;
}

export interface ChatSlotEntry<TProps = unknown> {
  readonly ownerId: string;
  readonly ownerRevision: string;
  readonly id: string;
  readonly order: number;
  readonly replacesMetaId?: string;
  readonly render: (props: TProps) => ReactNode;
}

export interface ChatSlotHandle {
  readonly slotId: string;
  readonly ownerId: string;
  readonly ownerRevision: string;
  isCurrent(): boolean;
  entries<TProps = unknown>(): readonly ChatSlotEntry<TProps>[];
  subscribe(listener: () => void): ChatKernelDisposer;
  dispose(): void;
}

export interface ChatSlotOutletProps<TProps = unknown> {
  handle: ChatSlotHandle | null | undefined;
  props: TProps;
  fallback?: ReactNode;
  filter?: (entry: ChatSlotEntry<TProps>) => boolean;
  entryFallback?: (entry: ChatSlotEntry<TProps>) => ReactNode;
}

/**
 * 浏览器微内核（v3）同步激活上下文：通过顶层具名导出 `export function activate(ctx)` 注入，
 * 无需静态导入新 SDK 符号，保证混合插件仍可在旧版 chat-ui-v1.js 下正常链接。
 */
export interface ChatPluginRuntimeContext {
  readonly pluginId: string;
  readonly pluginRevision: string;
  readonly signal: AbortSignal;
  query(method: string, payload?: Record<string, unknown>, options?: { signal?: AbortSignal }): Promise<Record<string, unknown>>;
  onDispose(fn: ChatKernelDisposer): void;
  readonly services: {
    provide<T>(serviceId: string, value: T): ChatKernelDisposer;
    list<T>(serviceId: string): readonly ChatServiceRecord<T>[];
    get<T>(serviceId: string): T | null;
    subscribe(serviceId: string, listener: () => void): ChatKernelDisposer;
  };
  readonly slots: {
    declare(slotId: string): ChatSlotHandle;
    contribute<TProps = unknown>(slotId: string, entry: ChatSlotContribution<TProps>): ChatKernelDisposer;
  };
  /** 受局部 ErrorBoundary 保护的槽出口组件，由 v3 宿主直接注入，避免旧 SDK 链接失败。 */
  readonly Outlet: <TProps = unknown>(props: ChatSlotOutletProps<TProps>) => ReactNode;
  readonly useSlotEntries: <TProps = unknown>(handle: ChatSlotHandle | null | undefined) => readonly ChatSlotEntry<TProps>[];
}

/** 侧栏顶部目的地行自包含视图扩展：插件可接管头像与行内主体文案，宿主保留外层按钮、状态标、快捷键与行菜单。 */
export interface NavigationDestinationView {
  renderLeading?: (props: {
    destination: NavigationDestination;
    active: boolean;
  }) => ReactNode;
  renderContent?: (props: {
    destination: NavigationDestination;
    active: boolean;
    time: string;
    preview: string;
    statusNode?: ReactNode;
  }) => ReactNode;
}

/** 插件界面模块的默认导出；v2 新增数据源可放进 providers 以兼容仅识别 v1 slots 的旧浏览器。 */
export interface PluginUiDefinition {
  slots: { [S in PluginUiMountSlotName]?: PluginUiRenderer<S> } & {
    "composer.suggest"?: ComposerSuggestProvider;
    "tool.icon"?: ToolIconProvider;
    "tool.summary"?: ToolSummaryProvider;
    "scope.meta"?: ScopeMetaProvider;
    "navigation.groups"?: NavigationGroupsProvider;
    "navigation.destinations"?: NavigationDestinationsProvider;
    "sidebar.panels"?: SidebarPanelProvider;
  };
  /** 可选扩展区：与 slots 合并解析，供同时需要兼容旧版前端的插件挂载 v2 数据源。 */
  providers?: {
    "scope.meta"?: ScopeMetaProvider;
  };
  /** 可选导航呈现自包含扩展：老 v1/v2 浏览器自动忽略，新宿主在局部错误边界内委派插件渲染行内内容。 */
  navigationViews?: {
    groups?: NavigationGroupView;
    destinations?: NavigationDestinationView;
  };
}

/** 在插槽元素里挂一个共享 React 的根；返回值可直接作为 mount() 的清理函数。 */
export function render(host: HTMLElement, node: ReactNode): () => void;
/** 输入框上方的一行状态提示。 */
export const Notice: ComponentType<{ children: ReactNode }>;
/**
 * 顶栏右侧的标记：图标加短名，alert 时变色；点开显示 children 面板，点外部或 Esc 收起。
 * 面板里的 code 显示为整块路径，带 data-tone="error" 的元素显示为错误色。
 */
export const HeaderMarker: ComponentType<{
  icon: ReactNode;
  label: string;
  alert?: boolean;
  ariaLabel: string;
  panelLabel: string;
  children: ReactNode;
}>;
/** 标记面板底部的一排文字按钮。 */
export const HeaderMarkerActions: ComponentType<{ children: ReactNode }>;
/** 单选菜单：触发按钮显示当前项，展开后每项带说明，可在底部附一句提示。 */
export const ChoiceMenu: ComponentType<{
  ariaLabel: string;
  value: string;
  choices: readonly { value: string; label: string; description?: string }[];
  note?: string;
  disabled?: boolean;
  onChange(value: string): void;
}>;
/** 过长时滚动显示的单行文字。 */
export const MarqueeText: ComponentType<{ children: ReactNode; still?: boolean }>;
/** 工具结果里的长文本：先给预览（tail 看末尾，否则看开头），可原地展开全文。不给 className 时是工具结果正文的外观。 */
export const ToolText: ComponentType<{ text: string; tail: boolean; className?: string }>;
/** 工具结果的通用数据展示：结构可展开，标量保留原文。 */
export const ToolData: ComponentType<{ value: unknown }>;
/** 发丝线分隔条：一行居中的低调状态，点开在下方展开 children；standalone 时左右两侧都画线。 */
export const SeparatorDisclosure: ComponentType<{ icon?: ReactNode; label: string; standalone?: boolean; children: ReactNode }>;
export function formatDuration(durationMs: number): string;
export function copyText(text: string): Promise<void>;
