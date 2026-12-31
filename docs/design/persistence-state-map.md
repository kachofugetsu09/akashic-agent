# Akashic Agent 持久化状态地图

> 当前历史迁移范围由 [0066](../decisions/0066-yoyo-current-baseline.md) 调整：旧迁移脚本只作为
> Git 历史证据，不再执行。下文记录的旧迁移变换不授权当前启动清理或重写任何旧数据；
> Yoyo 及未来 owner 迁移能力保留，现有 ledger、消息、备份和配置文件保留。


- 状态：accepted target / implementation
- 核对基线：`origin/main@31b976d82cbd5766e6450d7e287ceda71d9b7573`
- 核对日期：2026-08-07
- 目标读者：维护者、coding agent、迁移与备份实现者、评审者
- 关联条款：STA-001～STA-003、CTX-001、SES-001～SES-006、MEM-001～MEM-009、PLG-001～PLG-013、WSP-001～WSP-004、SCH-001～SCH-002、PRO-001～PRO-002、BAK-001

## 2026-11-14：后台空闲压缩边界

按 [0157](../decisions/0157-background-idle-compaction.md)，compaction owner 正常新增不可变摘要和一条 source=compaction 的静默 Output，并在同一 Ledger 事务推进 head。边界只含引用和统计，摘要预览只属于 UI 投影。既有 Message 与摘要不原位更新、不逻辑失效或物理减少；head 仍仅由原 owner 按 parent CAS 更新。失败整笔回滚，模型调用账保留；恢复读取原数据库与发行版身份，无新增清理或迁移权限。

## 2026-10-11：workspace 插件选择与配置（待评审）

[0109](../decisions/0109-workspace-owns-plugin-choices.md) 取代下文旧全局清单的现状描述。

| 对象与 owner | 正常增加/更新 | 失效、减少与恢复证据 |
|---|---|---|
| `bundle.patch.toml` / 当前 workspace 的安装与启停操作 | 增加完整插件 ID 的选择 row；启停只写 disabled，与 preset 相同时删行；没写的字段跟随 preset | 卸载保留 disabled row，防止 base 再启用；安装失败只恢复本次旧选择。没有插件数据删除权 |
| `plugin-stable.json` / 宿主 selection | 原子发布完整已验证输入；运行时只读取已提交选择 | 新选择替代旧指针，历史 journal/恢复事实按原合同保留；换内存指针不假装外部资源已回滚 |
| `config.input.json` / 插件配置事务 | 既有 revision 管理用户更新；bundle config 只初始化新目录 | 普通启动不覆盖现有配置，不因 row 改变而减少它 |
| 旧 `manifest.toml` 与 `disabled_builtin` / 一次性 Yoyo | `20261011_02_bundle_choices` 先保存完整恢复计划，再写 patch、退休 Core 字段 | 旧全局清单保留但不再被正常路径读取；Core 原文保存在同目录 `.before-bundle-choices.toml`，每个 workspace 保留 `runtime/before-bundle-choices.json`。共享 config/cache 与失败重试场景核对原消息和旁支字节 |

迁移不自动删除旧向量表、消息、附件、plugin-data 或外部插件数据。
源码回退使用旧 Core 与恢复计划；不能用代码回退撤销已发生的进程停止或外部发送。

## 2026-10-11：Ledger 派生向量（存储层待评审）

[0106](../decisions/0106-derived-vectors-use-separate-storage.md) 分离 `sessions-derived.db`。
Ledger 正常增加固定消息/模型向量，同键不同值拒绝覆盖；迁移只复制旧向量及导入标记，
不减少源表。卸载不删派生文件。只有显式清除派生库后才按缺失处理，重新计算不得修改
源消息、owner 或原库向量。派生库迁移前后完整行与源库字节比较是本层恢复证据；
Akasha 丢库恢复按 [0107](../decisions/0107-restore-missing-vectors-before-reading-memory.md)
补缺向量后装载原图；真实三轮学习的相同非空召回，以及消息库/学习图库字节不变，
共同证明该路径。模型不可用或空间改变时恢复明确失败。

## 2026-10-11：Ledger 持久化 owner 移交（待评审）

[0105](../decisions/0105-ledger-owns-business-storage.md) 将业务存储生命周期移入 Ledger 插件。
消息正常追加；正文的物理减少仍只由既有显式撤销/删除合同授权。owner 记录由原业务
owner 在同库事务内更新，附件和身份沿原导入/映射合同增加或更新，不新增自动清理。
入站 handoff 只有原成功结算路径物理移除；崩溃后保留并以原消息 ID 恢复。
瞬时 session admission 在旧依赖图收束后清除，卸载不删除持久数据和附件。
五项历史 Yoyo 步骤仅改变代码所在 bundle，保留 ID 和 SQL 行为；完整旧消息/绑定/
owner 行及提交后崩溃恢复是隔离验收证据，正式 workspace 未执行任何迁移。
补充旧 Core `bdcc1660` 实际发布的附件、渠道身份、pending handoff 验收：十张源表
完整行与 uploads 全部文件摘要在 Yoyo 和新 Ledger 启停后相同，公开端口能读回原值。
下文旧 `session/`、`bus/` 和 `infra/channels/` 路径对应当前 `plugins/ledger/` 实现。

## 2026-10-11：Gateway 配置与控制端点归属

Gateway 的固定输入与 Core 主配置分开。Core 不再解析 `app_server`；旧表由 Gateway
bundle 的复制、退休步骤转交，缺少 bundle 时保留源表并明确拒绝启动。

| 对象与 owner | 正常增加与原位更新 | 失效、物理减少与恢复证据 |
|---|---|---|
| Gateway `config.input.json` / Gateway 配置 owner | 默认值或用户配置请求保存当前输入；复制迁移只创建缺席输入或核对已有值，不覆盖冲突 | 普通卸载不减少。旧表退休前核对实际目标文件、完整值与 schema；原输入冲突必须先由用户明确选择 |
| Core `config.toml/app_server` / Gateway 迁移 bundle | 正常启动不再写此表 | 只有 `20261011_01_retire_gateway_config` 在完整复制且目标一致后移除该表；其余表、注释和权限保留。完整原始字节先以 0600 保存到 `<config>.before-gateway-config-migration.bak`，已有不同恢复点拒绝覆盖；文件替换后失败不能伪称已回滚 |
| `.app-server-token` / Gateway | loopback TCP 启用且文件缺席时以 0600 创建；已有 secret 只读 | 更新、停止与卸载不删除或重置 token；恢复须保留原字节与权限 |
| `akashic.sock` 或显式 Unix 端点 / Gateway 监听 effect | 当前监听建立 socket，并收紧到 0600 | effect 撤回发布端点并关闭连接，只移除本次监听 inode；保留被替换到同一路径的文件。socket 不是业务恢复事实 |

配置迁移不修改消息、身份、顺序或业务数据库；步骤失败保留已提交的复制结果，重试只执行
尚未完成的退休步骤。完整原配置恢复点、固定输入与 Yoyo 成功 receipt 共同说明执行结果。

## 2026-10-09：Session 与 Models 提交的故障边界

[0099](../decisions/0099-ledger-commits-use-wal-normal.md) 采用 WAL NORMAL。
普通进程崩溃保留已提交消息、owner 状态和模型账目；宿主断电或系统崩溃允许丢失最新提交。
已有增、改、失效与物理减少权限不变，不新增自动删除。工具 start 或结果丢失不能证明
外部效果未发生；宿主故障后的重复执行风险由维护者明确接受，恢复仍依赖实际保留的记录。

## 2026-10-06：取消强快照的授权边界

[0094](../decisions/0094-plugin-runtime-uses-installed-files.md) 取代下文普通运行所需的代码、
配置与 Skill 归档要求。Skill 使用时热读取，不增加 skill-files；旧目录、绑定、消息和
回执均保留，不在本次 refactor 中物理减少。文件修改由原文件 owner 负责，后续读取使用
当前内容；缺失或旧未完成绑定不兼容时明确失败。源码以 Git 基线为恢复点，验证仅使用
隔离 fixture。当前安装选择、配置、环境与操作回执的转换由显式升级 owner 完成。

以下旧段落涉及 PluginArchive、固定配置闭包和归档服务的描述均为历史事实；当前合同如下：

| 对象与 owner | 正常增加与原位更新 | 失效、物理减少与恢复证据 |
|---|---|---|
| `runtime/plugin-stable.json` / PluginSelection | 显式初始化 v2 空选择；安装与发布 CAS 原子替换完整当前输入元数据、最后一次提交和原归属凭证。候选仅在内存 | 替换当前选择，不追加历史 Root。缺失/损坏明确失败；无自动删除。升级前元数据备份与安装来源是恢复证据，不承诺历史环境重放 |
| 当前 `config.input.json` / 配置 owner | 首次默认配置、用户配置请求与声明迁移保存当前值；正常启动读取当前文件 | 普通卸载不删除；当前文件备份恢复，旧配置归档不参与运行 |
| reload DB 的 `config_updates` / 配置请求 owner | 增加请求与配置 revision；未提交正文仅留在该请求的 `pending_config`。已提交请求恢复到当前配置文件后清空 pending 正文，启动恢复结算未选请求时清空 | receipt 与错误保留，不删除历史行。Core migration 先做 SQLite backup、校验后转换表，原行身份及原字段保留；备份与当前文件用于恢复 |
| `runtime/plugin-python-environments/` / 安装 owner | 准备真实 venv、目录内 `environment.json` 与可替换缓存索引；本地构建需要的 source 留在该依赖环境内 | 无自动 GC；不是运行代码归档。旧 venv 原路径不移动，显式升级仅转换引用/元数据；解释器或依赖失效明确失败或显式重装 |
| bindings、消息与工具 receipt / 原 owner | binding 记录来源 generation 和业务 metadata；实际调用取得当前服务与 scope。消息和已完成结果继续追加及原样回读 | 不恢复旧图，不重跑已完成结果；旧未完成 Skill 格式明确拒绝。无新增删除权，完整数据库备份是恢复证据 |
| 旧 `plugin-archives/`、`skill-files/` | 已退役；普通运行无 reader/writer，不再增长。仅离线升级与 Core schema migration 读取必要旧元数据 | 不自动删除，升级验收逐文件校验原字节保留；旧实例恢复仍使用原备份与原 Core |

外置安装代码仅由原安装 owner 在实际调用、文件线程与资源排空后移除；plugin-data、
配置、消息和回执不级联减少。离线选择升级的写入范围与恢复步骤见 [操作手册](operator-deployment.md#从旧归档指针升级)。

## 2026-10-10：插件端点视图与命令声明

插件输入 v6 增加已验证的字面 `entrypoints` 声明。唯一选择 owner 在正常准备、
安装或更新时保存完整新输入，不原位改写 v5 descriptor 或其身份。旧输入仍读取，
没有命令声明就没有命令入口；不从损坏实现猜测声明。离线旧归档升级仍先保存原元数据，
按当前安装来源生成 v6 选择，恢复使用该元数据备份。没有 Message、binding 或配置正文写入。

`runtime/endpoints.json` 是当前 Root 端点登记的派生视图，不是服务、消息或选择的权威事实。
宿主启动先发布空视图；插件在监听器实际就绪后以 Effect 增加登记，换代或退出先撤下登记，
再关闭此前取得的监听资源。Root 是唯一登记 owner，宿主只将提出的完整视图写入临时文件，
以原子替换提交；写失败不改变内存登记，清理失败保留资源和 Effect 供显式重试。

完整替换可以减少当前端点条目，不减少插件数据、Message、binding 或回执。临时文件只在
本次写失败时由同一写 owner 清理；没有其它运行数据的 GC 权限。文件不承诺掉电持久，
不能恢复旧监听器；进程重启从原选择与实际就绪监听器重建。恢复证据是当前 Root 登记、
可连接地址与资源清理结果，源码回退使用 Git，不把该文件作为正式数据备份。

## 2026-10-07：消息前缀失效标记

`sessions.db/message_prefix_revision` 由 MessageLog 拥有，只保存一行可重建的派生版本。
新库初始化或显式 Yoyo 迁移增加表、初始行和三个触发器；不改写任何原 Message。
正常追加不更新版本。消息修改、删除、替换或在旧位置插入时，SQLite 触发器在同一事务递增版本，
使下一次增量读取重新取得完整快照；事务回滚同时撤回版本变化。
它不授予新的消息修改权，也不新增消息裁切、清理或删除路径。

普通运行不重置或删除标记；缺失行或部分 schema 会在启动时明确失败。
备份仍包含整个 SQLite 数据库及一致的 WAL 状态。恢复旧备份后，由原迁移入口重建标记；
标记不代替消息恢复证据。其读取合同见[执行边界](event-loop-isolation.md)。

## 2026-09-12：插件资产归属修订

用户授权正交插件重构后，当前实现停止由 Core 同步 `skills/`、`drift/skills/`
及 `runtime/plugin-skill-links.json`。下文记录的 Linker 正常写入/删除路径是旧版事实，
不再是现行恢复动作。已有目录、软链接、ownership journal 均保留，不自动迁移、
重建或减少；旧 pending 外部效果没有实际恢复证据时继续阻断，不能伪造完成。

以下是被 0094 取代的 2026-09-12 历史协议：当时普通安装只增加插件 artifact；每个 generation 准备自己的临时固定资产树，
在其全部快照租约排空后由 generation scope 清理。清理失败保留真实 owner 供重试。
Skill 消费者按当前快照取得该代资产；持久工具绑定另存不可变 skill-files 归档，
没有新增自动 GC、消息修改或 plugin-data 减少协议。历史源码和本次修改前的
Git archive 是源码恢复点，不代表正式 workspace 已迁移；本任务未操作正式数据。

## 2026-09-30：旧执行与摘要写入源码退役

当前普通执行使用 MessageLog 和 Message/Turn 投影；旧 SessionStore 的 Turn 写入、
attempt 重放、Session 模型历史投影及 compaction prepare/persist 链已无运行入口，
本次只删除这些源码。新摘要由 compaction 插件的 `owner_records` 保存。

旧 `turns`、compaction、prepare、消息和附件的 schema 与既有数据全部保留；
旧摘要读取、来源审计、pending prepare 删除屏障和明确的 orphan release 恢复路径
仍然保留。下表中的旧写入协议仅描述历史事实，不授权恢复普通写入或清理旧数据。
本次没有迁移或操作正式 workspace；源码恢复使用修改前 Git 备份，正式数据恢复
仍需对应 workspace 的一致备份，不能以源码回退代替。

## 2026-10-03：Project 默认目录与 Session 当前目录

[0085](../decisions/0085-project-default-and-session-working-directory.md) 增加普通插件的目录状态，不迁移或改写旧 Session、消息或记忆。

| 对象 | 增加与原位更新 | 失效与物理减少 |
|---|---|---|
| `sessions.db/owner_records` 的 Projects 记录 `directory`、`created_directory` | 创建时可与项目同事务写入目录；`created_directory` 固定原创建意图，缺失表示旧请求未选目录。之后仅允许首次显式绑定从 null 写 path；rename/archive 合并原字段 | 路径缺失保留值，不能改绑/清空，无自动减少协议；workspace 一致备份恢复 |
| 浏览器 `akashic.project-create.<id>` | 提交前保存 ID、名称、记忆策略和可选目录；旧请求缺少目录仍可重放 | 只有确认创建或用户停止尝试才清除；刷新不自动重试，不撤销服务端提交 |
| standard_tools 的 `directory:<session>` | 真正创建 Session 时与 Session 行同事务快照，含 null；切换按 revision CAS | 旧记录缺失保持未设置；失效保留路径，不 mkdir 或回退；无自动减少协议 |
| standard_tools 的 `directory-switch:<effect>` | 与 cwd 更新共同增加固定结果，原 key 幂等重放 | 无自动 retention；恢复原 receipt，不猜测新 cwd |
| cwd 和 AGENTS 的实时请求材料 | 每次新模型请求重新读取；不进入永久 Input 或 persona | 删除/切换撤下旧材料，实时提醒不进入 model.facts reminder，也不接续旧 opaque 会话；模型请求审计与已冻结恢复请求仍按原 owner 保留 |

运行 workspace 与代码目录分离；外部 worktree 由显式 Shell/Git 操作创建和删除，本功能不获得 prune、reset 或历史删除权限。正式数据与部署未在源码实现任务中操作。

## 2026-10-06：Docker 自部署运行证据

消息与工具回执仍只正常追加，部署等待不改写既有正文或终态。
宿主 `run/self-deploy/<request>.json` 由提交入口创建、worker 更新状态；目标与原调用身份
固定，同调用不同目标拒绝。Core 的 `workspace/runtime/closed/<boot>.json` 和 Controller
的 `workload-controller/closed/<controller>.json` 由各生命周期 owner 在正常清理后增加。
旧记录不覆盖、不自动删除；身份失配或证据缺失只阻断部署。正式迁移仍由原 Yoyo owner
在维护锁下执行，恢复沿现有 activation receipt，不把源码回退当作数据回滚。

## 2026-10-06：模型生成持续恢复

[0092](../decisions/0092-model-generation-recovers-until-output.md) 由 Models 在每次物理请求前
增加 started，随后只结算该次真实响应/失败、已知 usage 和下一次允许时间。原终态不改写；
新 started 孤儿仅在 owner 死亡有证据后结算并继续原请求，未确认 owner 不抢跑。
Message、ToolResult、冻结请求与旧失败记录不删除、不改写；只有瞬态 Reply 草稿被撤下。
不新增 schema 或自动减少协议；恢复以两份原账本和既有源码基线为证据。
默认模型恢复不再采用 90 秒总窗口；旧调用的时间与终态不因本决定改写。

## 1. 这份地图怎样使用

这份文件不只回答“落了哪些文件”，还回答每类数据怎样增加、怎样原位更新、怎样逻辑失效、什么条件才允许物理减少。它先陈述代码事实，再提出设计意图推断。两者不能混用：

- **F（fact）**：能从当前代码、schema 或已存在的仓库说明直接确认。
- **I（inference）**：根据代码结构推断的产品意图，等待维护者确认。
- **G（gap）**：当前实现或文档没有给出完整答案，不能自行补齐。
- **T（target）**：已经由 accepted 决策确认、但当前代码尚未实现的目标状态；不得写成现状证据。

本文件不是删除白名单。一个对象被标为派生或诊断数据，不等于普通 refactor 可以删除；删除、重建、迁移和保留期仍需明确 owner、备份、完整性检查和用户授权。

## 2. Workspace 到底是什么

`<workspace>` 是一个显式选中的 **Akashic 运行实例工作区**，也是该实例主要的持久数据根。启动时按 `--workspace PATH`、`AKASHIC_WORKSPACE`、`config.toml:[runtime].workspace` 的优先级选出一个目录。此后，Akashic 在这个目录里继续同一批会话、记忆、调度和自主流程状态。

它不是源码仓库，也不是 Git checkout 或 Git worktree：

```text
Git repository / worktree
└── 代码、测试、项目工作手册、Git 历史

Akashic <workspace>
├── 用户与 Agent 的对话：sessions.db、uploads/
├── 记忆：memory/*.md、memory2.db、akasha.db
├── 旧主动岛保留数据：proactive.db、wake_proactive.db、drift/drift.db
├── 操作状态：schedules.json、proactive_quota.json
├── 插件运行数据：plugin-data/
├── 插件能力投影：skills/、drift/skills/ 软链接
├── 待迁移兼容路径：mcp/servers/、手工 skill 目录
├── 诊断证据：observe/、trace、subagent-runs/
└── 当前进程控制：lock、PID、readiness、socket、token
```

切 Git 分支、删除代码 worktree 或做代码 refactor，不应改变 Akashic workspace。反过来，迁移或恢复 workspace 也不等于迁移源码和 Git 历史。后文出现裸词 `workspace` 时，都指这个运行数据根。

workspace 仍不是完整运行环境的全部。模型 Provider credential 已随 connection 进入 workspace；显式主配置、旧或非模型全局凭据、全局插件安装清单、插件代码缓存和外部插件 canonical source 仍可以位于它之外。这些对象要通过 companion manifest 单独列出，不能靠猜测 HOME 路径补齐。

## 3. 用“增、改、减”阅读持久状态

本文固定使用四种变化，避免把所有写入都含糊地叫“更新”：

- **增加**：INSERT 新行、追加记录或创建新文件；旧事实仍然存在。
- **原位更新**：同一身份的记录改变字段、状态或当前值；要列出允许变化的字段和状态机。
- **逻辑减少**：旧记录被 supersede、消费、终结或标成 inactive，但物理内容仍在，可继续审计。
- **物理减少**：DELETE 行、删除文件、截断日志或用较少内容覆盖旧内容；必须有明确 owner、触发条件和恢复办法。

代码里存在 `DELETE` 方法，只证明存储层具备能力，不证明普通运行、重构或后台清理拥有调用授权。没有写明物理减少协议的对象，默认不得自动减少。

### 长结果折叠与回读

`content_view` 不增加归档库或 seen 状态。Tools 追加原文或回读位置范围；ReAct 冻结请求的
来源位置，Models 的成功响应与 Output 一起追加首次展示证据。旧消息、原文、附件和回执不改写，
无新增物理减少协议。恢复依赖原 sessions.db；具体 owner 与增改减见
[0081](../decisions/0081-content-views-keep-original-messages.md#持久化失败与恢复)。

### 3.1 对话与附件

Visuals 生成的自包含 HTML（旧版为 `akashic.visual.v1` JSON）是下表既有不可变附件的一种文件，不增加独立存储 owner。
工具只导入新文件，并在 workspace `visuals/` 留一份只增加的工作副本供其他工具引用；删除副本不影响附件；禁用、卸载或刷新只释放预检资源和临时页面状态，不减少附件、引用或消息。
恢复核对原文件 hash/size，沿既有 workspace 备份；见 [0117](../decisions/0117-visuals-are-message-attachments.md)。

| 对象 | 正常增加 | 允许的原位或逻辑变化 | 允许物理减少的条件 |
|---|---|---|---|
| `sessions.db/messages` | 每次持久化一批新消息时 INSERT；同一 session 的 `seq` 单调增加且不复用 | 正常收发不改旧正文；当前代码存在显式 `update_message`，但它是否属于获授权产品语义仍待确认 | 只有用户主动撤销消息或删除会话/线程，管理命令才能 DELETE；带 `control_turn_id` 的显式 interaction 只能整组原子撤销，并声明目标、cascade、备份和审计 |
| `sessions.db/sessions` | 新 session INSERT，并由 Session admission 固定 attributes；已有 session 的新消息仍追加到 `messages` | `visibility` 与 `learning` 创建后不变，同 ID 属性冲突失败；其余允许更新的名称、时间、高水位、当前 compaction generation 和主动流程时间等 metadata 沿既有 owner；`last_consolidated` 只能由 checkpoint 提交事务推进；`deleted_at` 只由用户显式软删/恢复原位写（yoyo 只增加列），软删是逻辑失效、消息物理保留，见 [0086](../decisions/0086-session-soft-delete-and-akasha-replay.md)；`title` 由用户显式重命名/清除原位写；启用自动标题时也允许首条输入按 SES-012 条件写入空值（yoyo 只增加列），空值回到首条消息推导、不改变 `updated_at`，见 [0087](../decisions/0087-session-title-override.md) | 只有用户主动删除 session/thread 时，由 session 管理边界级联删除 |
| `sessions.db/channel_identities` | `ChannelIdentities` 在首次渠道接纳时 INSERT 唯一 recipient；显式 yoyo 只为已知旧渠道迁移 metadata | provider identity move 只替换同一行的 `chat_id/updated_at`；不创建或改写 Session。失败接纳按精确版本恢复原路由，其他接纳已覆盖时不回滚 | 失败且尚未提交 Input 的接纳可按 receipt 删除本次新行；用户显式删除 Session 时，由原 Session 删除审计事务调用 identity owner 的窄函数删除对应 recipient。整库 backup 同时保存路由；普通 turn、卸载和 candidate discard 无清理权 |
| `sessions.db/channel_identity_migrations` | 已知旧渠道的显式 yoyo 或首次正式 identity write INSERT durable marker | marker 不更新；即使失败接纳撤销路由或身份表为空，旧 Session metadata 也不再拥有路由裁决权 | 普通 Session 删除、失败接纳、插件卸载和维护不得删除；只随用户明确删除/恢复整个 workspace 而减少，整库 backup 是恢复证据 |
| `sessions.db/attachments` + `attachment_imports` | Core Channel artifact import 先固定 intent，再以不可覆盖文件发布和 ready row 增加 immutable artifact | import 只按 `prepared → file_published → artifact_committed` 推进；ready metadata、hash、size 与 storage key 不原位改写 | 当前没有普通自动减少协议；Session/插件删除只减少 binding，不删除 artifact；物理减少必须是用户明确的数据管理操作并先做引用扫描、备份与 hash 验证 |
| `sessions.db/message_attachments` | user/assistant message 与 ordered artifact IDs 在同一 SessionDB transaction 增加 | binding 不原位改写；`extra.attachment_ids` 必须与表完全一致 | 仅随用户明确删除对应 message/session 的既有级联减少；不得连带删除 `attachments` row 或 artifact bytes |
| `sessions.db/session_compactions` | 每次 committed compaction INSERT 新 generation，保存 lineage、source_ref、canonical `source_plan_digest`、tail、summary、usage 和模型容量；included 必须与 receipt digest 相等，excluded 仍写 session-local digest ledger | 只允许设置 `invalidated_at/invalidated_reason` 逻辑失效字段；generation、provenance、source_plan_digest、summary 和 tail 不原位改写；缺列非空旧 schema 不回填 | session 删除 cascade；用户删除 interaction 时失效命中 generation 及 descendants，物理删除没有普通运行协议 |
| `sessions.db/session_compaction_prepares` | Included compaction 在跨文件 receipt/Markdown effect 前 INSERT 一条 incarnation-scoped durable prepare，固定 source seq/message IDs 与 retained tail | 同一 source_ref/generation 只能幂等复用完全相同的 fence identity；prepared_at 不改变 source identity | 无 receipt 的 pre-effect orphan 只由 compaction recovery 清除；pending 时 message/interaction/session destructive mutation 必须阻断并返回带 audit identity 的 409；session 管理删除可按同一 SessionDB 事务 cascade prepare |
| 候选新链 Skills 的 `plugin-data/skills-builtin/skill-files/<tree_ref>/` | 形成 `load_skill` binding 或投影 always 技能时，以内容地址保存完整技能目录；正文与相对资源一起落盘并 fsync，不再复验树或正文摘要 | 已发布目录不改写。binding 保存来源、资格与 tree ref；读取旧 binding 时忽略正文摘要字段，不改写原记录。新安装产生新 ref，旧 ref 仍能打开 | 无自动减少或 GC。随 workspace 备份保留；恢复直接打开原 ref 并读取 `SKILL.md`。非法引用、目录或正文文件缺失明确失败，不重新读取当前安装 |
| 候选新链 conversation 的 `owner_records/command:*` | 执行前只增固定 Input 与 handler binding 的 intent；结果正文由稳定 ID 的 Message 独占 | 不原位改变 intent。失败和暂停后按原 binding 查询领域 receipt；abandon 使后续调用失效，已发生效果不伪称回滚 | 无自动减少。原生 SQLite 备份同时保留 intent、binding 与结果；恢复不可重跑未知副作用 |
| 候选新链 Delivery 的 `owner_records/delivery:*`、`confirmed-message:*` 与 `confirmed-time:*` | 首次选择固定原 Sink；实际发送或查询确认 delivered 时，与回执同事务增加首次确认时间索引 | Delivery 独占发送阶段和回执，`confirmed_at` 表示本地确认时间。跨 Sink 的同一 Message 仅登记首次确认；旧缺失时间保持 NULL，不补造。两个索引是无正文的派生引用，首次写后不改写 | 无自动减少、重建或回填。只读历史查询使用同一数据库快照，不取得发送或领域 ACK 权限；SQLite 备份同时覆盖 Message、回执与索引。索引提交失败整体回滚，按原效果查询恢复 |
| 候选旧执行迁移 `history.record`、`history.turn_input` 与 migration manifest | 迁移 owner 只增完整 raw turns 归档、明确映射的未落 Input、pause 和同事务 receipt | 旧 messages 的身份/正文/source 不变，旧 turns 停写但整表保留；无独立渠道 receipt 的 open 记录不升级来源。已停止的 failed/interrupted/cancelled 旧工具链无领域 receipt 时按 [0061](../decisions/0061-archive-stopped-legacy-executions.md) 完整归档并记录不续跑原因；queued/in_progress 仍停止迁移 | 不减少 messages、turns、附件或向量。原生备份、原行 digest、映射与提交前后完整性检查提供恢复证据；正式 workspace 尚未执行 |
| 候选新链 `owner_records` 的 compaction `summary:*` 与 `head:*` | compaction 创建只读摘要记录，包含完整消息来源、parent/generation、正文与模型调用出处；摘要与 head 同事务提交 | 只有该 owner 可按 parent CAS 推进 head；摘要只允许完全相同的幂等重放，不覆盖旧 generation | 无自动减少协议；旧 ledger/prepare/receipt 保留。恢复读取原生 SQLite 备份；发布失败整笔回滚。第 08 层候选已接入生成、原始归档读取与 Output 使用引用；旧摘要由 `20260908_01_legacy_summaries` 只增转换当前有效祖先链；version 0 保存完整原行与 digest，不补造模型调用或输出上限。失效旧分支和 prepare/receipt 保留；非空 prepare 拒绝转换。迁移回执 `migration:legacy-summary-v1` 与记录/head 同事务增加且不自动减少；删除失效与正式 workspace 切换仍待验收 |
| `sessions.db/messages.metadata` | Message writer 随新消息一次 INSERT 普通 JSON 附加信息；Core 检查大小和插件写入归属 | 随正文不可变；同 ID 重放核对完整 metadata，不更新。插件卸载或版本不支持只使解释不可用，字段仍保留；反馈与消费进度归插件自己的记录 | 无自动减少协议，物理减少只随已批准消息管理操作。加列迁移先保存 SQLite 一致备份，核对完整旧行、rowid、外键与 integrity_check；不改旧 body、不搬旧内容块。未接纳新消息时可在维护窗口恢复迁前全库；已经接纳新消息时须保留新库，不能用旧备份覆盖新增事实 |
| 旧 `sessions.db/turns` | 当前普通执行不再写入；Turn 从 Message 投影得到，旧表与数据保留 | 旧状态和 items、usage、error、final response 保留，当前执行不再推进旧状态机 | 当前只有显式 thread/session 删除路径可以减少；是否另设 retention 仍待确认 |
| FTS 与 `message_embeddings` | 由新消息触发建索引或计算向量 | FTS 可以从正文重建；embedding 迁移属于独立流程。Akasha 确定性重建必须复用 sessions 中已存向量 | 用户撤销/删除原始消息时同步减少，或由独立索引维护流程重建；上下文裁切无权删除 |
| `uploads/` | 每个新附件写入新的 UUID 文件 | 当前没有生产代码原位改写附件；消息引用决定附件仍然有效 | 消息仍引用时必须保留；当前没有引用计数、级联删除或 GC 协议，因此不得按年龄、当前 prompt 是否使用或代码清理自动删除 |
| `uploads/artifacts/` | Core Channel import 以固定 artifact ID 创建不可覆盖 regular file，并 fsync 文件与目录 | 已发布文件不可原位覆盖；SessionDB ready row 是可见性 owner，orphan 只由 audit 报告 | 当前没有普通自动删除协议；candidate discard、Turn 失败、Session 删除、插件卸载均无权删除；未来 GC 需单独合同、完整引用扫描与可恢复备份 |
| 旧 `mobile.db/mobile_attachment_imports` | 已退役；当前代码不再新增或更新。既有行曾固定设备上传与 Core artifact ID 的映射 | 未结算行及引用仍属于历史恢复证据；本次源码清理不推断它们已完成 | 无当前自动清理 owner。物理减少须独立盘点原库、artifact 引用和完整备份；不得反向删除 Session artifact |
| 旧 `mobile.db/mobile_command_receipts` | 已退役；当前代码不再新增或更新。既有行曾保存设备命令回执 | processing 与未结算 handoff 仍需按原证据判断，不能按过期时间推断完成 | 无当前 TTL 或自动清理 owner。物理减少须独立确认回执、附件映射和 handoff，并保留 SQLite 备份 |
| `sessions.db/session_admissions` 与 `inbound_handoffs` | MessageBus 在暴露输入或发布附件前，固定完整 handoff 与 Session ID 租约；新 Session 的租约不创建 Session 行 | 失败或取消只释放执行 binding，保留耐久恢复 owner。首条 Input writer 提交时才创建 Session；旧客户端 claim 已停止新增 | 正常成功提交或明确失败结算后，Bus 才消费 handoff 并释放租约；旧未结算 handoff 不因入口退役而删除。不减少 Message、上传、artifact 或映射 |
| `backups/interaction-deletions/sessions-<uuid>.db` | 每次 interaction 撤销前通过 SQLite online backup 创建完整 SessionDB 快照，并以 `integrity_check` 验证 | 已发布快照不可原位更新；路径随删除响应与审计日志返回 | 当前没有自动 retention；只有名称明确、目标精确的备份管理操作可以删除，不能由普通清理或下一次撤销覆盖 |

这里所说的“`sessions.db` 默认 append-only”，精确含义是：**数据库中的完整对话正文 `messages` 在正常运行中只追加，只有用户主动撤销消息或删除会话才允许减少。** SQLite 文件整体并非字面只追加，因为 `sessions` 元数据和派生索引都有受约束的 UPDATE/重建路径。当前 dashboard 已暴露旧消息编辑接口；是否保留这项 UPDATE 例外，是需要维护者明确回答的实现与意图差异。

只读 `MessageCatalog.sessions` 与 `MessageReader.read_page/read_tail` 在固定读事务内返回目录、消息和资源引用；不增加、更新、逻辑失效或减少任何持久事实。统计来自真实行，历史空洞不填补。UI 展示只消费这一页事实，不能持有日志 writer、任意 SQL 或绑定打开能力；查询前后整库一致性与另一连接追加期间的固定前缀测试为证。

一次回复可通过 `MessageReader.incremental()` 取得本程序共用的只读视图：首次按需读取前缀，后续按原 `seq` 补入已提交的新消息。旧前缀只保留不可变的解码对象，不保存新的持久事实或工具结算状态。完整上下文消费者仍取得原前缀，CallRef、晚到结果和 abandon 规则不变。

工具结果等待从原调用的消息开始订阅，原调用触发首次回执检查，之后只追赶新增消息；订阅前已提交的结果或 abandon 仍可被发现。清理等待从本程序的起始序号订阅，旧消息不可能包含覆盖这段新工作的 abandon。两者仍读取原 owner 的回执并等待真实资源释放，不因结果晚到而改变调用归属。

视图在每次读取的短事务内核对同一日志连接的 [SQLite `data_version`](https://sqlite.org/pragma.html#pragma_data_version)。MessageLog 自身正常只追加；其他连接提交的编辑、删除等变化使旧解码前缀失效，下次读取从数据库重建。调用方已有事务时直接读该事务，不保留可能回滚的新增行。视图随本程序及仍持有它的工具/清理调用释放，仅减少临时内存，不减少消息、调用账或其他权威状态。回归覆盖增量解码、同 head 外部修改、事务回滚和分页期间外部提交的一致性；不引入 schema 或迁移。

消息读取还可共享已解码的不可变 `Message`：`MessageLog` 用实际 SQLite 行的全部字段作为弱引用键，每次读取仍执行 SQL，外部改写得到不同对象。缓存只在调用者仍持有 Message 时存在，不能阻止消息对象释放。metadata 的预算与命名空间规则由 Message 构造边界负责。

模型请求也只有临时冻结视图。一次 `MessageProjection` 保存上一份请求的行；下一轮仍重读调用账、执行内容 renderer 和工具名称查询，只有新值完全相同时才复用已冻结行。附件批量读取只返回当前 Session 内的已有引用，模型调用批量读取只返回重放所需的状态与 binding identity；它们不获得新写入权限，不减少任何持久状态。

### 3.2 记忆

| 对象 | 正常增加 | 允许的原位或逻辑变化 | 允许物理减少的条件 |
|---|---|---|---|
| `MEMORY.md`、`SELF.md` | Markdown owner 从已消费压缩摘要的精确 Message 提炼新事实 | 经校验操作、首次 before-image、atomic replace 与 applied receipt 发布；普通提炼的用户事实及 retract 仍须有真实用户 Input 证据 | MEM-014/0116 授权超额章节按长期价值压缩、合并或舍弃低价值条目；模型只解释已有条目。逐次操作、来源和不可覆盖的写前副本保留恢复证据，不减少来源 Message、topics 或未超额章节 |
| `VEDA.md` | 已安装 Prompt 包的 setup 在首次配置时只在缺失时创建默认人格 | Prompt 包的显式 `persona.py` 恢复入口仅在用户明确要求时原子更新，并先备份原始字节 | 正常运行没有删除协议；候选 setup 使用隔离 workspace，不能回写正式文件 |
| `PENDING.md` / `PENDING.snapshot.md` | 在线路径不再增加 | Markdown plugin 启动迁移先把两份原始文本和 digest 写入 immutable receipt，再确定性合入 MEMORY | 合入和 `PENDING.retired.md` 发布成功后才清空旧文件；任一步失败由 receipt 重启收敛 |
| `RECENT_CONTEXT.md` | 旧版本曾由近期会话生成投影；新安装不创建 | 新语义不读取、不原位更新 | 仅由 DAG 最后阶段 R06 在备份、完整性检查和 config 归档成功后删除；失败恢复原文件 |
| `consolidation_writes.db` | compaction plugin 为 `session_compaction_receipt` INSERT immutable crash-recovery receipt | v4 保存 source-plan digest、实际 runtime/model/usage 并发布新 profile fact；旧 v3 只恢复 ledger 和保留审计；同 key 内容漂移 fail-loud | receipt 是恢复与审计证据，当前没有自动删除或跨库 cascade |
| `markdown-profile-writes.db` | Markdown owner 按 `source_ref + kind` 增加操作 draft、首次 before-image 和 applied receipt；提炼 draft 与会话进度同事务提交 | pending 重放同一操作；独立整理及超额剪枝不推进会话进度。applied 区分文件提交与前提失效冲突；已应用 child 后不再重写迟到 ancestor，旧版 receipt 只读保留 | 当前没有自动删除协议；它是 Markdown 档案及旧 PENDING 的恢复证据，超额剪枝不减少 receipt |
| `memory2.db/*` | 无当前 writer；经典记忆退出前曾写入结构化记忆和替换关系 | runtime 不再读取、导入或更新 | 只作为历史归档备份，不自动删除 |
| `akasha.db` | 固定算法读取 `sessions.db/messages` 和已有 `message_embeddings`，增加图、激活和查询记录；重建与在线学习共用同一个 `MessageConsumer` | 可以用同一组输入确定性重建；用户整组撤销 interaction 后由 Akasha owner 串行全量替换；只读 Inspector 从既有表派生视图，不新增状态；重建不调用 LLM，也不重新解释历史 | 只能由显式 sidecar rebuild/maintenance 或 interaction 撤销协调流程替换；模型或维度不匹配必须 fail-loud；缺少固定向量的单个 turn 明确跳过并记账（`consumption.skipped`），不计入图 |
| `memory/akasha-graphs/<摘要>/akasha.db` 与 `manifest.json` | MEM-013 的 isolated 范围第一次有成员 Session 时建立；与 default 图同一 `MessageConsumer`，只消费路由到本图的 Session，从成员第一条消息开始学习；`manifest.json` 记录 `v2:` 前缀的有序维度元组 JSON 键 | 与 `akasha.db` 相同：同输入确定性重建，显式重建逐图建立恢复点（`backups/rebuild/graphs/<摘要>/`）后原子替换；本 PR 旧预览图不自动搬迁或回退读取 | 与 `akasha.db` 相同，没有自动减少协议；范围归档不删除图文件 |
| `sessions.db/owner_records` 的 Akasha `scope-policy` 子空间 | 每个 `(维度, 取值)` 至多一条 `{learn, recall}`（旧记录缺少 recall 时为 true），只在该取值尚无 Session 时由同一写事务创建；缺失即 global | 不允许原位更新；同值重放幂等，不同值失败 | 无减少协议；改写需要另行批准的重建协议 |
| `sessions.db/owner_records` 的 `projects` 记录 | Web 先提交 Akasha 策略，再以稳定 ID 请求 projects 插件按 `project:<id>` 创建项目记录（名称、原始创建名称、归档标记、创建时间）；原始名称只用于同 ID 创建重放 | 只允许改名和归档；归档后不再接纳新 Session，原始创建名称不更新 | 无删除协议；历史 Session 的 scope 必须始终能解析到记录；未确认 Web 请求留在浏览器 localStorage，刷新只读并单独展示，用户显式继续才以原 ID/策略重放；停止尝试只删本地请求，不撤销服务端事实 |
| `sessions.db/sessions.attributes.scope` | SES-010：Session 首次接纳时由 conversation 调 `SESSION_ADMISSION` 写入；空 scope 不写键，旧行字节不变 | 不允许原位更新；冲突接纳失败 | 只随 SES-003 删除 Session 一起减少 |
| 新链路 `sessions.db/owner_records` 的 Akasha `recall:*` | Akasha 在实际查询完成后只创建一条版本化出处，含绑定、查询来源、图版本、命中 Message 引用及顺序，不复制聊天正文；单条最多 1 MiB、45 个命中 | 正常路径不原位更新，也不随后续学习改写。模型取消或未生成最终回答不使“发生过查询”失效；该记录不证明请求已发送或消息已送达 | 无自动减少协议。恢复读取同一 workspace SQLite 备份，失败的记录事务不发布引用；未来删除必须由独立管理合同列出已有 Citation 的影响。本项属于第 08 层新接口，正式插件接线仍待完成 |

### 3.3 自主运行、扩展与控制状态

| 对象 | 正常增加 | 允许的原位或逻辑变化 | 允许物理减少的条件 |
|---|---|---|---|
| `proactive.db` | H3 后当前 runtime 不再写；H2 historical decoder 只读旧 tick、step、delivery 与 continuity | 只有名称明确的 owner handoff 可以推进连续性；当前无写 owner | 不随代码升级清理；delivery dedupe、cooldown 和连续性状态在交接前阻止 activation |
| `wake_proactive.db` | H3 后当前 runtime 不再写；H2 historical decoder 只读 runs、observations、hazard monitor，inventory 读取 active continuity | reservoir/ACK 只由目标 source adapter 交接；其余 continuity 当前无写 owner | 不随代码升级清理；未交接 ACK、tombstone、quarantine、消费、hazard/context/timer 状态阻止 activation |
| `drift/drift.db` | run、step、journal 持续追加 | continuum、cursor、global note 和 self state 原位更新 | 日志可以另定 retention；cursor、journal 和下一轮选择所需状态必须恢复，不能按临时 trace 清空 |
| `schedules.json` | 获授权的 add 创建 job | reschedule 更新同一 job；one-shot 执行完成或错过 grace 后保留为 `enabled=false` 逻辑终态；整份 JSON 以 candidate 原子替换 | 只有明确 cancel 操作可以移除 job；损坏文件不能解释成用户取消了全部任务 |
| `proactive_quota.json` | 动作增加当前窗口计数 | 新窗口滚动时重置计数并更新当前状态 | 这是当前计数器的状态迁移，不是用户历史删除；损坏不得静默重置 |
| `PROACTIVE_CONTEXT.md` | H3 后初始化与 runtime 均不再创建或写入；H2 按 exact bytes/digest 只读归档 | 用户或获授权文件工具仍可修改既有文件；Wake archive consumer 未接通前 activation `BLOCK` | 当前没有自动清空或删除协议；代码升级不得用默认模板覆盖已有内容 |
| `proactive_pending.md` | H3 后旧 paired-documents writer 已删除；H2 只盘点既有非空内容和 intents | 只有后续名称明确的目标领域 owner handoff 可以改变 | 非空 pending 或 active intent 在 owner 缺失时阻止 activation；代码升级不减少正文或 intent |
| `plugin-data/` | 已激活插件在自己的 opaque 目录增加数据 | 由插件 schema 和 owner 决定 | 普通卸载只删除代码和能力投影，保留数据；永久删除必须使用名称不同的用户操作、影响预览、备份和再次确认 |
| `web-auth/`（workspace root） | `web-auth` 插件首次启动创建 `secret`、`account.json`（scrypt 摘要）与 `initial-password`；登录写 `sessions.json`，本机命令写 `tickets.json`；全部 `0600`、加 `lock` 文件锁后原子替换 | 设置密码删除 `initial-password` 并只保留当前会话；`web-passwd` 清空全部会话；会话从签发起固定有效期（记住 90 天，否则 24 小时）；票据 120 秒过期、一次即删 | 停用或卸载插件保留目录，重新启用原账号继续有效；忘记密码只能本机重置，不提供远程找回 |
| `plugin-data/computer/state/` | Computer Workload 中的 Chromium 增加并原位更新 profile；Gateway 更新活动状态；OpenCLI 更新登录刷新状态 | 容器停止、插件更新、禁用或普通卸载只让数据暂时无 writer，不改变或删除登录资料；重启只清除 Chromium 自己的 `Singleton*` 临时锁并收束未完成 activity | 只有名称明确的 Computer 数据永久删除操作可以物理减少；必须先停唯一 Workload writer、备份整个目录并核对恢复方式 |
| `plugin-data/computer/screenshots/` | Computer MCP 以原子替换增加截图文件 | 普通卸载保留该有界集合 | Computer MCP 是唯一删除 owner：每次成功写入后只保留最新 32 张，并删除遗留临时文件 |
| `plugin-data/models-builtin/modelsdev-capabilities.json` | 用户同步模型且远端目录通过边界校验时保存裁剪后的 models.dev 能力快照、schema、ETag、摘要和抓取时间 | `models` 插件以 `0600` 临时文件完成 fsync 后原子替换；刷新失败保持最近可信快照不变，读取损坏时降级到随包目录 | 普通卸载和同步失败不删除；只有名称明确的模型缓存重置或整个 workspace 删除可以减少，删除后首次离线同步会退回随包目录或 unknown |
| `runtime/plugin-reloads.sqlite3` | 每次热重载增加 transaction 与阶段事件；首次启动 candidate/formal runtime 前固定 old/new snapshot、old/new generation、base/candidate artifact pointer 与 `runtime_owner_boot_id`；已有 candidate 时 stable watchdog 加入同一 transaction，不另建 owner | 同一 transaction 按状态机更新 phase、failure resource、recovery target/action、单调 attempt 和 retry receipt；failure 只允许 `cleanup_failed → degraded` 单调强化且 target 不可覆盖，终态只能由 exact Host retry 成功后收束；同 boot 不做进程清理，新 supervised boot 只按已记录 old boot ID 恢复 | 当前没有自动 retention；恢复和事故审计仍依赖的记录不得自动删除，artifact/Host tombstone 只在对应 retry receipt 成功后减少 |
| `plugin_updates`（同一 reload DB） | 可见更新前增加旧完整指针、实际候选指针、该插件原启用状态；新增 nullable `input_ref`，在固定 archive descriptor 后只由同一 update owner 从 NULL 填一次；资源 reload 首次创建时同事务固定关联 | `phase` 仍只记录安装恢复点；selection CAS、`accepted` 同步点和 active Fiber 是分离事实。旧行 `input_ref=NULL` 不猜测、不重放；安装错误留在原记录。后台续接真实失败沿用同一行 `error` 记失败阶段和异常类型，配置请求沿用 `config_updates`。等待或可恢复的排空超时不写安装失败；恢复为 active 后原安装失败由 `previous_error` 展示。当前 `UpdateStatus` 读取 `input_ref`、selection、generation/Fiber，并保留当前 required-health failure；任意同一 `update_id` 重复安装拒绝。caller cancellation 只放弃等待，宿主继续结算；宿主 deadline 结束 accepted 等待并撤销迟到提交许可，但已进入的物理 installer、cleanup 和 busy owner 仍须结算并可恢复 | 无自动删除或 data reduction；回退不减少旧 artifact、plugin-data 或消息。新 schema 由显式 yoyo 原生备份、旧 schema 与 fresh/ALTER 后两种已知 schema 核对后只增列，旧 reload/events/rows 保持不变；owner 需保留唯一命名备份、`integrity_check` 与人工恢复路径，普通启动拒绝旧/未知 schema，不自动迁移或整库 downgrade |
| 原生包更新来源（`plugin_update` 的 `native-updates` 作用域，现有 `owner_records`） | 提交安装前按宿主新生成的更新 ID 追加原会话和可选的固定发送者、地址。工具安装仍用原作用域。来源记录不存命令、证明、源码或阶段 | 按原 ID 只读更新事实。等待、失败、需要重启、被取代、激活各自沿用独立的 `<id>:result-<事件>` 消息。正文与首次选路同事务提交，重启只读原选路和投递回执 | 无新表或自动删除。恢复依赖原会话库及 reload DB。安装登记前中断可能只留下来源，不能据此重跑安装、猜测结果或切换地址。旧插件忽略新作用域 |
| `plugin_package_checks`（同一 reload DB） | 在线安装 owner 在 `armed` 事务内按更新 ID 追加固定制品 HEAD、声明与宿主实测缺项 | 只用于该次决定和指针中断结算。当前启用依据仍为工作区选择。用户补齐条件再启用不改旧结果 | 不自动删除或回填。迁移先备份为 `.before-update-decisions.*.bak`，完整保留旧行 |
| `plugin_update_observations`（同一 reload DB） | 失败的原输入实际恢复就绪时追加 `recovered`。等待被取代或选择 CAS 移出输入时追加 `superseded`。通过 `plugin_update_input` 找已提交的精确输入，每种事实每个 ID 至多一条，不覆盖原错误 | 重选、摘要淘汰或进程退出不改变原结果。未恢复的失败仍可查，已经取代的请求不能再记恢复。未知旧请求不从当前选择反猜 | 不自动删除。与包检查同一次显式 Core 迁移 |
| `plugin_contract_restarts`（同一 reload DB） | 安装 owner 完成合同更新、固定新输入后按 `update_id` 追加重启要求；新 schema 由显式 Core yoyo 原生备份后只增加该表 | 不复制 input ref 或安装 phase；UpdateStatus 结合当前 selection 与实际 generation 投影 `restart_required` / active，旧 generation 可继续服务和被管理 | 不自动删除；保留旧更新、制品和业务数据。恢复证据为 `.before-contract-restart.*.bak`、完整旧行、`integrity_check`、新进程加载与禁用/卸载实际结果；不自动降级 |
| `runtime/plugin-jobs/outcomes.sqlite` | generation-scoped plugin job 首次 admission INSERT semantic job/event/interval identity、exact snapshot/plugin/model generation、artifact/source/handler/lifecycle identity 与 queued 状态 | 同一 invocation 只按 queued→running→terminal/retry_pending 状态机更新 attempt、phase（handler/provider/documents）、error 与 result digest；跨 generation redelivery 复用同一 semantic key，不新建第二次 effect；documents phase 只由 ActivityHost forward recovery | 当前没有自动 retention；这是 event dedupe、取消与 crash recovery 证据，普通插件卸载、重载或日志清理不得删除。workspace 备份应以 SQLite online backup + integrity_check 保存；只有后续名称明确的 retention/插件数据管理操作可减少 |
| `runtime/deliveries/settlements.sqlite` | 不再增加：旧持久投递实现已删除，现行发送与恢复由 `plugins/delivery` 拥有 | 无；没有代码读写该文件 | 当前没有 DELETE 或自动 retention；文件是旧 provider effect、Session projection 与领域 settle 的历史证据，物理删除需单独授权 |
| `runtime/proactive-documents/intents/<invocation-id>/` | `ProactiveDocuments.prepare_pair()` 在 DB effect 前创建，保存两份 old state（bytes 或 absent marker）、完整 new bytes、expected digest、idempotency key 与 fsync receipt | 无 DB receipt 时只允许 abort 并保持正文原状态；有 DB receipt 时只允许 ordered replace/forward recovery；partial replace 依据 old bytes 恢复两份原始状态 | commit/abort terminal receipt、目标 digest 与目录 fsync 均完成后才能删除该 intent；启动恢复不得按年龄猜测 orphan。workspace 备份必须与 outcomes.sqlite、两份 Markdown 一起覆盖该目录 |
| `config_updates`（同一 reload DB） | 每个自身配置请求增加 request ID、旧/新 input ref；宿主更新 accepted/selected/active/failed 与错误 | 当前 selection 和实际 generation 决定是否生效；启动只恢复已选输入，不重试未提交请求 | 不自动删除；Core migration 先备份只增表。配置、凭据、历史与归档保留；关闭/卸载不减少业务状态。恢复证据为原 journal 备份、完整输入归档、selection 与实际 Fiber |
| `runtime/plugin-stable.json` | 明确新 workspace 或显式升级创建 null 选择；缺失或损坏不能由启动补建 | 插件底座在完整正式组合闭接纳初始化成功后原子替换完整 Root 引用；已提交或结果未知时不得回写旧值冒充回滚 | 无自动删除；备份同时保留所引用的完整组合与组件归档，恢复从该引用加载，不重选当前源码或配置 |
| release `backups/deploy-*/state/`、`manifest.json` 与可选 env/unit/CLI 副本 | 仅部署者选择 `--backup` 时创建；state 在 Core/Bridge 停止及 maintenance/publication 锁内、迁移和安装前保存 | manifest 固定文件清单与 digest；SQLite 使用逻辑备份与 integrity check。备份不批准迁移，旧 step 的局部恢复机制不等于全状态备份策略 | 不自动恢复或删除；部署者决定恢复范围、外部 owner 停写与数据兼容性。首次初始化备份由部署者自行安排，详见[部署操作手册](operator-deployment.md) |
| release `activation/deploy-*.plan.json`、`deploy-*.json`、`active.json`、`previous.json` | 每次尝试保存固定清单和阶段；目标镜像返回完整发布结果后先记回执，实际身份与完整选中 Fiber 核对后才写 active | 同一 attempt 可更新 phase/error；publication 记录实际 Root/组件，不是数据回滚证明。active 是当前成功边界，previous 保存被替换的 active。resume 只重试仍匹配该 publication 且未被后续 active 取代的启动/验收 | 不自动删除；旧 failed/attempt-external/settlement 文件原样保留作来源证据，不再作为永久门禁。缺少完整发布结果时由部署者检查 Root/cache/ledger 后重新制定清单，未决 reload/install 仍由实际 owner 结算 |
| `runtime/plugin-archives/` 中完整组合记录 | 插件底座追加内容寻址记录，保存全部组件引用及 previous 选择；同一内容不覆盖。显式历史归属转换产生 v2 Root，另引用同目录不可变转换凭证 | 记录不可变；只有 stable 指针选择哪份记录可变化。后续 Root 沿用凭证引用；孤立凭证不生效 | 无自动 GC；恢复必须同时保存组件代码、固定配置输入、完整组合与转换凭证。旧 Core 须恢复其支持的旧 Root，插件数据由各插件负责 |
| `runtime/plugin-archives/` 中历史发行版归属凭证 | 部署者审核来源与数据归属后，由发布器按精确清单追加；绑定基线 Root、清单摘要、目标发行版及原 component/cache/data 身份 | 不原位更新；只在完整 Root CAS 后生效。停用或退役不释放原数据身份，漂移明确失败 | 无自动减少。首次 receipt、旧 cache 与业务数据不改写；以原 Root、全部归档及部署前元数据备份恢复。协议见 [0082](../decisions/0082-distribution-owned-plugin-composition.md) |
| `runtime/plugin-rollout-fact.json` | 旧反馈 reader 与孤儿 startup writer 已退役，不再新增 | 既有文件不再参与插件选择或反馈，不自动改写 | 本次仅删除代码，不删除既有文件；没有新增自动清理协议 |
| `runtime/plugin-skill-links.json` | legacy adoption 或首次插件 Skill/Drift skill 投影时创建 ownership registry；每次链接切换先原子写入含 old/new 的 pending journal | 目录项切换后原子提交 `links` 并清除对应 pending；进程重启只在实际链接仍等于 old 或 new 时收敛，用户文件、未登记软链接和第三种状态 fail-loud | 只有插件 disable/uninstall 或 generation 切换的 linker owner 可以删除已登记且 target 匹配的投影链接并移除对应 ownership；不得删除用户文件、普通目录、未登记链接或外部 canonical source。registry 是重建与恢复证据，当前没有整文件自动删除协议 |

H4 后 Core 配置、Setup、Prompt、Dashboard 与 Mobile Runtime Inspection 均不再读取旧主动岛状态。
任意空或非空 `[proactive]` 在打开 workspace-backed Model Registry 前失败；这只删除代码入口，
不授权修改上述旧数据库、Markdown、quota 或 plugin-data。
| `migrations.sqlite3` | Yoyo 在 migration step 成功后记录唯一 migration ID | 已应用回执保持不变；新增迁移只追加新的成功回执 | runtime 没有删除或回滚回执权限；只随用户明确删除整个 workspace 而减少，恢复依赖 workspace 备份与 SQLite 完整性检查 |
| `model-registry.sqlite3` | onboarding 或设置事务增加含 credential payload 的 connection、model 和 role binding，并增加单调 revision；`model_definitions.context_window`/`max_output_tokens` 与各自 source 保存模型 capability snapshot | connection 的 key/token、Base URL、模型字段和角色绑定可原位更新；Codex token refresh 不增加模型 revision，其余成功模型事务增加 revision，旧 execution generation 只在 lease 归零后失效。预算 owner 只读取当前 generation 的 `context_window`、`max_output_tokens` 及字段来源；遗留 `effective_context_percent`/`compaction_trigger_percent` 列仅为 v1 schema identity 保留，完全惰性，不是配置或 capability source | 用户显式取消模型选择时，由 Models 在备份和 revision CAS 后删除该配置，清除其角色绑定；旧聊天会话引用回到当前 default，删除 default 则按 ID 选择仍可用的已选模型，没有候选时明确未配置。向量模型不跨空间回退；Message、Session metadata、调用账、凭据和向量数据不减少，普通模型切换不得 cascade；新数据库和备份创建时使用 `0600`，打开既有数据库与创建宿主锁时在初始化边界收紧一次；普通读写不再逐次检查或修复文件权限，WAL/SHM 由 SQLite 管理 |
| `model-registry.sqlite3/model_calls` | Models owner 在 driver I/O 前追加一次 `started`，保存 binding 与请求摘要；不保存请求正文、原始输出或 credential | `_BoundChat.complete` 在调用 ID 通知完成后开始单调计时；首个非空文本/思考片段只更新一次 `first_token_ms`，driver 返回/抛错时与真实 usage/error 状态一起更新 `duration_ms`。无流式首段、通知失败和旧行对应耗时保持 NULL；新结算的 `failure` 保存错误类型前缀与脱敏诊断，旧失败行不改写；`next_attempt_at` 在该次失败结算时固定，恢复沿原 key 和 attempt；重开不刷新允许时间或显式次数上限。配置 revision 不变，重连只读，无自动重放或逻辑失效 | 当前不得自动减少。yoyo `20260906_06_model_call_timing` 在锁内核对已知 schema，先备份再原子加两列，并逐项核对旧字段。恢复证据为 `backups/model-call-timing/<id>/model-registry.sqlite3` 及 manifest；本轮只在一次性测试库演练，正式库未迁移 |
| 旧 `data/mobile/master-keys.json` | 已退役；当前代码不初始化、轮换或导入。既有文件可能仍用于旧数据恢复 | 无当前 writer；不能以源码删除推断密钥已无引用 | 无自动删除协议；名称明确的旧数据清理须先备份、扫描引用并验证恢复；原 keyset manifest 是恢复证据 |
| `sessions.metadata.model_selection` | conversation 从真实 Input 的显式 model ref/effort 增加版本化对象，与新 Message 同事务提交；原 schema1/字符串继续只读 | 用户显式切换时更新该对象，并移除旧字符串 override；无选择输入与同 ID 重放不改 metadata。MessageWriters 按实际 Context 登记独占键，MessageLog 是新链唯一 SQL writer | 用户选择“跟随默认”时只移除 model_selection 与旧 override；无变化 clear 保留 SQL NULL，其他 metadata 不变。卸载不删保存值，原 Message 不改写或减少；SQLite 事务失败整体回滚，数据库备份和跨重开读取证明恢复 |
| 插件贡献的 Skill/Drift skill | 插件 source 持有 skill 正文；安装把版本化副本发布到 cache，generation 从模块 `skill_roots` / `drift_skill_roots` 属性建 catalog | workspace `skills/` 和 `drift/skills/` 软链接随 active generation 重建 | 禁用/卸载插件可以移除已安装副本、catalog 和软链接；外部 canonical source 不归 workspace 或卸载流程所有 |
| 插件贡献的 MCP | static manifest 提供 import-free admission identity；V3 `apply` 用 `MCP_SERVERS.register(...)` 建立 Fiber-owned runtime，generation readiness 核对两者完全一致后发布 catalog | 插件升级或热重载按 generation 原子替换，旧代随 lease 排空 | 禁用/卸载插件移除 MCP catalog 和 runtime；plugin-data 不级联删除 |
| 旧 `mcp/servers/*.toml` | runtime loader、watcher、admin 与 workspace 初始化入口均已删除；既有目录不再被读取 | 无当前 writer 或热加载路径 | 用户确认且备份后可删除既有惰性目录；MCP 只通过 V3 插件 artifact 与 generation catalog 发布 |
| `memes/manifest.json` | workspace 初始化时创建空 manifest；Meme 插件和管理 Skill 按显式用户操作增加类别与素材 | Meme 插件按 manifest mtime 重载；Dashboard/Skill 可原位更新 manifest 和类别目录 | 仅明确的 Meme 管理动作可在备份后减少；插件卸载、candidate discard 和 Core 清理不得删除正式素材根 |
| 诊断 JSONL、`subagent-runs/` | 运行和调查持续追加产物 | 通常不原位改写 | 当前缺少统一 retention；没有策略前不得假装它们会永久存在，也不得擅自 prune 事故证据 |
| lock、PID、readiness、socket | 进程启动时创建 | 随当前 boot 更新 | 由进程生命周期 owner 在停止或重启时移除；它们不是业务事实；`.app-server-token` 作为持久 secret 单独处理 |

### 新链路候选 Delivery 状态（第 09 层）

`message_push` 的目标消息使用原工具 key 派生的稳定 ID，只通过 Delivery 的同库事务追加正文与首次选择。Tool owner 另存最终参数与工具结算，Delivery 保存原发送回执；没有第二份目标正文。Tools 的可选 binding state 由实际工具校验配置后固定（如当时的 Sender bindings），随既有不可变 binding descriptor 保存；未经处理的配置不另存，不增加业务状态表。程序的固定工具目录只引用原 binding ID，恢复不改写原 descriptor。当前 `ToolRef` 和 `ToolView` 只活在 composition Root 内；搜索结果是普通 ToolResult，目录只进入本次 system；成功 wire replay 进入既有 `model.facts` ContentPart，不新增 loaded、grant、LRU、TTL、epoch 或工具目录表。 模型调用解码被拒绝时，ReAct 只向 Output 追加 `model.tool_rejection` 内容（原 wire 请求与拒绝原因），Model owner 校验和重放；不生成 ToolCall、ToolResult 或 effect。该内容不原位更新；摘要只令其退出请求视图，物理减少仍仅限明确撤销或删除会话，当前不得自动减少，恢复证据为原 Message 与 model 调用账。文件或 URL 在参数准备时导入 Artifact；参数失败或授权拒绝可以留下未引用的已发布附件，沿原无自动 GC 合同保留。新 `ARTIFACT_IMPORT` 只授权导入，不授权读取、删除、改消息或改其他 owner 状态。

| 对象 | 正常增加 | 允许原位变化 | 物理减少、owner 与恢复 |
|---|---|---|---|
| `sessions.db/owner_records` 的 `plugin:delivery/selection:*` | 首次选路创建完整目的地集合、原消息所在 Session、实际恢复 owner 与 passive 选择；空集合也保存选择事实 | 首次选择不可变，显式新增目的地只创建新的发送记录，不改旧集合 | 无自动减少；Delivery owner 与按消费者区分的 cursor/全部 prepared 同事务提交；显式来源可用同一事务追加通知和选路，使用 sessions.db 原生备份恢复 |
| 同 owner 的 `delivery:*` | 显式消息/目的地 key 固定实际 binding 与地址 | prepared → started → delivered/rejected/failed；started 只按原 query/幂等合同恢复，failed 是本次发送终态；明确撤回仅允许 prepared → rejected，明确 retry 才允许 rejected → prepared | 正文与附件只引用 Message/Artifact；未解决效果与原 binding 不自动删除。旧 ledger 的接管尚待可靠映射，未知状态保留并明确停止转换 |
| 同 owner 的 `cursor:*` | 每个 Session 首次消费创建位置 | 仅在该消息选择与全部 prepared 同事务成功时单调推进 | 不以 cursor 证明外部发送成功；不减少 Message 或来源 ACK，恢复重新查询原发送记录 |

### 输入交接与会话接纳 owner（第 10 层前置部分）

两张表沿用原 schema、同一 sessions.db，不复制数据或新增迁移：`InboundHandoffStore` 独占 handoff API；`SessionAdmissions` 独占处理租约。SessionStore 不再拥有这两组数据管理 API；尚存的会话删除 owner 必须在同一删除事务内读取租约屏障。

| 对象 | 正常增加 | 原位变化与逻辑失效 | 物理减少、owner 与恢复 |
|---|---|---|---|
| `inbound_handoffs` | MessageBus 在暴露输入前保存完整 payload 与原去重身份 | pending payload 不原位变化；同一身份只复用相同内容 | 旧路径仍须原 terminal 提交，新 CHANNEL_INPUT 须 Message 已提交，随后明确完成才 DELETE；失败、取消和进程退出保留可恢复行；由 InboundHandoffStore 执行，SQLite 备份和重开恢复测试为证 |
| `session_admissions` | SessionAdmissions 在写事务内核对 Session 存在并 INSERT 租约 | 不更新；打开数据库不会使租约失效 | 处理 owner 明确释放才 DELETE；唯一 runtime 已取得 workspace 独占权后可明确清理异常退出的旧租约；接纳和并发删除仍由 SQLite 写锁串行化，不减少 Session 或 Message |

### 渠道身份独立 owner（第 10 层前置部分）

`ChannelIdentities` 只拥有 identity 与 marker 两张表，不依赖旧 SessionManager、SessionStore 或 Turn 表。Core 只传渠道名、provider identity 和 recipient；来源规则留在 adapter。Telegram 直接读取路由，QQ 不再保存未被读取的第二份内存映射。

`20260906_04_channel_identities` 在隔离副本执行：先核对 schema 与待迁移数据，再创建可恢复 SQLite backup，最后在单一事务增加路由和 marker。Feishu、QQ、默认 Telegram 和配置中的 Telegram 名属于已核对历史规则；未知渠道不迁移。按原 `(updated_at, key)` 顺序保留最后一个同名 identity，Telegram trim/lower，其他 identity trim。已有 marker 时不再解释旧 metadata；未标记却已有路由时失败。配置中的下划线按精确渠道前缀匹配，不作为 SQL 通配符。

原 Session/messages 全部字段和正文不变；没有原位 metadata 更新、消息减少、缓存回写或自动清理。迁移中断回滚后可重试；完成后重跑不增加备份、不重置 marker 或覆盖后续路由。旧用户删除仍在备份和审计事务内减少对应 identity；本次不提供尚未批准的新 Message 删除协议，也不宣称正式运行时已切换。


### 聊天导航偏好

`plugin:akashic_clients` 的 `owner_records` 中，`navigation:pins` 是 WEBUI-009 的唯一服务端置顶
记录。显式置顶追加类型与稳定身份引用，显式取消只移除指定引用；整个有序列表在既有 OwnerStore
事务内原位更新，不另存标题、成员、rank 或 pinned 字段。首次读取不创建记录。目标失联、项目
归档、插件停用、分页缺席都不自动减少引用。目标已软删（[0086](../decisions/0086-session-soft-delete-and-akasha-replay.md)）
同样不自动减少引用：pins 接口继续返回引用，但不再返回该会话的 pin 行，恢复后原样可用。
没有自动删除记录或 Session/Message cascade。
恢复依赖原 sessions.db/OwnerState；重新打开数据库保留准确顺序。代码回滚不删除这一记录。
浏览器的项目展开状态是独立本地呈现偏好，不参与服务端备份、scope 或学习路由。

### 会话已读水位

同一 owner 中，`read:<session_id>` 记录该会话已读到的消息 seq（[0114](../decisions/0114-shared-session-read-marks.md)）。
只由 Web 在可见页面实际加载消息后上报，服务端截断到当前 head，事务内只前进不后退。
`read-baseline` 在首次使用时一次写入：当时已有的会话按当时 head 视为已读，之后出现的会话从 -1 开始。
会话软删、恢复或插件停用都不减少记录；没有自动清理或 cascade。恢复依赖原 sessions.db/OwnerState。
浏览器旧的本地已读记录不迁移，只在服务端不提供水位时作为退路。

### 3.4 Workspace 之外的 companion state

| 对象 | 正常增加 | 允许的原位或逻辑变化 | 允许物理减少的条件 |
|---|---|---|---|
| 显式 `config.toml` | 用户增加 channel、plugin、memory 和进程配置；模型迁移后只保留 workspace registry 标记 | 由配置管理动作修改静态当前值；它可能位于源码目录或任意 `--config` 路径 | 只能由明确配置管理动作删除；workspace 迁移不能假设它一定随目录存在 |
| `~/.akashic/auth.json` | 旧安装、非模型配置或其他 workspace 可以增加 credential ID；0026 后本 workspace 的模型不再以它为 owner | 兼容 owner 可以继续更新自己的 credential；模型 Yoyo 只复制被当前 workspace 引用的值，不原位修改旧文件 | 当前 store 没有通用删除 API；模型迁移不得因当前 workspace 已复制就删除可能被其他消费者引用的 credential |
| `~/.akashic-plugin/manifest.toml` | 安装时增加 plugin/package identity；运行时加载该插件后取得 Skill/MCP 声明 | enable/disable 更新 entry | 明确卸载时移除对应 entry；这只减少安装清单和能力，不删除 workspace 内 plugin-data |
| `~/.akashic-plugin/cache/` | 插件安装在 staging 校验后发布插件代码、Skill 和 MCP runtime | 更新版本时原子替换并可回滚当前安装事务 | 明确卸载可以删除代码与能力 cache；它不是外部 canonical source，也不授权删除 plugin-data |
| 外部插件 canonical source | 用户在独立源码仓库创建和提交 | 通过该仓库自己的 Git 工作流演进 | 只受该源码仓库的用户操作管理；Akashic workspace 备份、插件卸载和 cache 清理都不拥有它 |

### 3.5 Companion 安全边界涉及的临时与可衰减状态

旧 Mobile receipt 和 durable inbound handoff 已停止新增；已有持久行及其恢复证据在专门清理前保留，不能因移除入口而自动删除。

本节把 [0017](../decisions/0017-one-person-companion-security-boundary.md) 采用的 receipt、durable inbound handoff、MCP reservoir 和 control replay 规则落到状态地图。它们不是 `sessions.db/messages` 的删除授权，也不改变同一位用户跨渠道的连续性。

| 对象 | 正常增加 | 允许的原位更新/逻辑终态 | 物理减少条件 | owner 与恢复证据 |
|---|---|---|---|---|
| MCP reservoir event | source event、cursor、score、timestamp、payload 增加；坏 item 进入 quarantine 记录 | score/ack/cursor/consumed/decayed 按状态机更新；旧池只作为衰减 wake mass | 最小驻留期已过、分数低于 decay floor，且 ack/cursor 提交与 payload 删除处在同一可恢复事务 | Wake/MCP owner；source cursor、accepted/quarantine 快照、ack/delete 提交证据 |
| Control replay ring | 每个 live turn 追加 replay event | 每 turn ring 最多 256 events/4 MiB；terminal 进入最多 5 分钟 grace；runtime reaper 按 wall clock 回收；live subscriber 不受 eviction 影响 | 每 turn或全局高水位回收临时 replay；terminal 超 5 分钟后回收；不得减少 SessionStore；索引不变量损坏必须 runtime fatal | Control owner；`replay_truncated`/`replay_expired`、snapshot、SessionDB unchanged |
| Execution spill/log | 当前 execution 追加输出或 spill 文件 | active → terminal；cleanup 未确认时保持 `cleanup_degraded` 和 owner | execution 结束且删除确认；cleanup 失败保留 path/identity，不报告已回收 | Execution owner；registry、path/size/lifetime、cleanup report |

上述状态的容量拒绝、quarantine 和 cleanup 失败只影响当前 operation/item/unit。权威 schema 损坏、owner 无法建立或提交结果不可判定时，按 `ERR-001` 与 `SEC-010` fail-loud；不得写入空成功或静默丢弃。

### 3.6 退役客户端数据的恢复边界

旧设备密钥、receipt、handoff、OTA publication 与客户端缓存可能仍存在于正式 workspace 或旧设备。新代码不写入这些对象；本 PR 不物理删除。只有后续名称明确的清理操作，在列出准确路径、引用、备份和恢复演练，并完成前后完整性检查后，才能减少它们。`sessions.db/messages` 不因客户端退役而减少。

## 4. 再看上层所有权

```text
启动参数 / AKASHIC_WORKSPACE / config.toml
                    │
                    ▼
             ┌──────────────┐
             │ 显式 workspace│
             └──────┬───────┘
                    │
      ┌─────────────┼──────────────┬────────────────┐
      ▼             ▼              ▼                ▼
┌──────────┐  ┌──────────┐  ┌────────────┐  ┌────────────┐
│Session   │  │Memory    │  │Proactive   │  │Plugin/MCP  │
│Manager   │  │Runtime   │  │Runtime     │  │Runtime     │
└────┬─────┘  └────┬─────┘  └─────┬──────┘  └─────┬──────┘
     │             │              │               │
     ▼             ▼              ▼               ▼
 sessions.db   memory/*.md    proactive.db     plugin-data/
 migrations.sqlite3
 uploads/      memory2.db     wake*.db         插件 Skill/MCP catalog
               akasha.db      drift/drift.db   workspace 能力投影
```

workspace 之外还有两组明确的全局状态：

```text
~/.akashic/auth.json              旧模型迁移输入与非模型兼容凭据
~/.akashic-plugin/manifest.toml   已安装/启用插件目录
~/.akashic-plugin/cache/          已安装插件代码缓存
```

因此，“整个 workspace 已备份”可以覆盖已迁移模型及其凭据，但仍不能推出“系统已完整备份”。显式 `config.toml`、旧或非模型全局凭据、全局插件清单和插件 canonical source 仍在 workspace 之外。

## 5. 状态根与选择规则

| 对象 | 当前代码事实 | 上层 owner | 当前含义 |
|---|---|---|---|
| `--workspace PATH` | 最高优先级；`main.py::_workspace_from_args` 解析并写入 `AKASHIC_WORKSPACE` | `main.py` | 本次进程使用的状态根 |
| `AKASHIC_WORKSPACE` | 未给 CLI 参数时使用 | `main.py` | 显式环境级 workspace 选择 |
| `config.toml:[runtime].workspace` | CLI 和环境变量都为空时使用 | `main.py`、`agent.config` | 默认 workspace 选择 |
| 显式 `--config` | 可把主配置放在任意路径 | `main.py`、setup | 运行配置根，不保证位于 workspace |
| `AKASHIC_PLUGIN_HOME` | 未设置时回退 `~/.akashic-plugin` | `agent.plugins.manifest` | 全局插件安装根 |
| `~/.akashic/auth.json` | 旧配置或显式 JSON store 使用；已迁移模型不再回退读取 | 当前无代码读取方（原 `agent.model_runtime.auth` 已删除）；文件本身仍不自动删除 | 迁移输入、恢复证据与非模型兼容凭据 |

**F-001：** runtime 的大部分可写状态已经从显式 workspace 派生。模型 credential 属于 workspace connection；旧或非模型全局凭据与插件安装状态是有意保留的例外，而不是 workspace 内的隐式目录。

**G-001：** 当前没有一个单独 manifest 同时声明主配置、workspace、旧或非模型全局凭据、插件清单和外部 plugin source 的完整恢复集合。

## 6. Workspace 当前文件结构

下面的树只列当前生产代码会创建、读取或写入的核心对象。旧 Mobile publication 与数据库已移到 3.6 节的退役状态清单；插件仍可在自己的 `plugin-data` 中保存额外文件，因此它不是穷尽所有第三方数据的固定 schema。

```text
<workspace>/
├── sessions.db
├── migrations.sqlite3                 Yoyo 迁移成功回执
├── sessions/                         目前只创建目录，未找到生产写入者
├── schedules.json
├── PROACTIVE_CONTEXT.md              旧安装可保留；新 init 不创建
├── proactive_pending.md              旧安装可保留；H2 只读盘点
├── proactive.db                      旧安装可保留；H2 只读
├── wake_proactive.db                 旧安装可保留；H2 只读/交接
├── proactive_quota.json              旧安装可保留；无目标 owner 时 BLOCK
├── uploads/
├── plugin-data/
│   ├── default_memory-builtin/
│   │   ├── config.local.toml
│   │   └── recall_inspector.jsonl     v3 inspector 追加式诊断证据
│   ├── akasha-builtin/
│   │   └── config.local.toml
│   └── <plugin>-<marketplace>/
│       ├── config.local.toml          可选
│       ├── .kv.json                   可选
│       └── <plugin-owned files>
├── memory/
│   ├── MEMORY.md
│   ├── SELF.md
│   ├── veda.md
│   ├── PENDING.md                     仅升级遗留输入；在线不再创建
│   ├── PENDING.snapshot.md            仅升级遗留输入
│   ├── PENDING.retired.md             一次迁移的原始边界归档
│   ├── consolidation_writes.db
│   ├── markdown-profile-writes.db
│   ├── markdown-profile.lock
│   ├── markdown-profile-update.lock
│   ├── memory2.db                     退役经典记忆归档
│   ├── akasha.db                      akasha engine
│   ├── MEMORY.bak.md / SELF.bak.md
│   ├── backups/
│   ├── veda-backups/<UTC时间>/VEDA.md
│   ├── spawn_trace.jsonl
│   ├── proactive_config_trace.jsonl
│   └── proactive_rate_trace.jsonl
├── drift/
│   ├── drift.db
│   └── skills/                        插件 Drift skill 软链接投影；仍兼容手工目录
├── skills/                            插件 skill 软链接投影；仍兼容手工目录
├── mcp/
│   ├── servers/*.toml                 现有直装兼容路径，目标是迁入插件
│   ├── backups/<server>/*.toml        直装兼容路径的声明备份
│   └── <legacy server files>          不再作为新增能力的 canonical 安装位置
├── observe/
│   └── recall_inspector.jsonl         v2 兼容名字；迁移后与 plugin-data 文件同 inode
├── subagent-runs/<job-id>/            子任务产物
├── runtime/
│   ├── plugin-stable.json            唯一完整组合选择；缺失须显式升级
│   ├── plugin-archives/              不可变组件与完整组合记录
│   ├── plugin-reloads.sqlite3         插件热重载事务与恢复阶段
│   ├── plugin-jobs/outcomes.sqlite    插件 background job 幂等与恢复状态
│   ├── deliveries/settlements.sqlite  旧持久投递的历史记录；已无代码读写
│   ├── proactive-documents/
│   │   └── intents/<invocation-id>/   paired Markdown old/new bytes 与恢复回执
│   ├── plugin-rollout-fact.json       退役反馈文件；既有内容保留
│   └── plugin-validation/<generation>/ 候选隔离 plugin-data 副本
├── memes/manifest.json
├── .app-server-token
├── .instance.lock
├── .supervisor.lock
├── .supervisor.pid
├── .runtime-ready.json
└── akashic.sock                       Unix 控制面启用时
```

`bootstrap/init_workspace.py` 只准备 Core 配置、迁移起点和基础目录；它不创建 `memory/VEDA.md`。已安装 Prompt 包由通用 `main.py setup` 运行自身 setup，在首次配置时只创建缺失的 `memory/VEDA.md`，并对空、损坏或 I/O 失败保持明确错误。新安装不创建 `memory/RECENT_CONTEXT.md`、`PROACTIVE_CONTEXT.md` 或 `proactive.db`；已有这些旧文件即使在 `init --force` 下也不覆盖或删除。附件、诊断记录和插件私有文件按对应普通能力首次使用时创建。

## 7. 会话、消息与附件

### 7.1 `sessions.db`

| 表 | 写入 owner | 上层使用者 | 代码事实 |
|---|---|---|---|
| `sessions` | `session.store.SessionStore`，由 `SessionManager` 协调 | channel、AgentLoop、dashboard | session metadata、时间、高水位和当前 compaction generation |
| `channel_identities` | `session.identities.ChannelIdentities`；旧 Session 审计删除调用同模块事务函数 | Core Channel 接纳与只读 recipient resolve；Telegram 地址解析 | 唯一 durable recipient；失败接纳仅 CAS 回滚路由，Session/messages 不参与。旧删除保持同一审计事务和备份；新 Message 删除合同仍待批准 |
| `channel_identity_migrations` | `session.identities`；显式 yoyo 只接收已知旧来源规则 | 迁移与 Channel identity 写入 | 每个 channel 的永久标记；运行时不扫描 metadata，未知来源不因通用迁移而被写入空标记 |
| `session_compactions` | `session.store.SessionStore`，由 Core checkpoint owner 请求 | prompt replay、Markdown reconciliation、删除恢复 | append-only generation lineage、source provenance、retained tail、summary、usage 和失效状态 |
| `interaction_memory_reconciliations` | 已退役 | 无当前 consumer；turn-effects Yoyo 备份 SessionDB 后删除旧表 | 不保留兼容读写路径 |
| `messages` | `SessionStore` | prompt 历史、dashboard、Akasha、检索工具 | 原始 user/assistant/tool 消息和单调 `seq` |
| `attachments` / `attachment_imports` | 独立 `session.artifact_store.ArtifactStore` + 物理 `ChannelAttachmentArtifactStore` | v3 Channel、Message/Session read projection | ready metadata 只 INSERT；import 正常由 prepared → file_published → artifact_committed，非终态允许记录错误，最后两张表同事务提交；无逻辑失效、普通删除或自动 GC。恢复使用同 ID 与 hash 的原文件、import 记录和 SQLite 备份 |
| `message_attachments` | 新链路为 `MessageLog` 追加事务；旧链路仍由 `SessionStore` 管理 | prompt/read adapter、Channel history | 新链路由 ContentReferences 固定有序引用，不保留 direction/extra 投影；旧链路仍保持原投影合同。追加时与正文同事务；只随用户明确的数据管理操作减少，附件本体不级联删除。恢复证据为正文、绑定顺序、外键与 SQLite 备份 |
| `turns` | control/runtime 持久化路径 | 控制面、恢复和审计 | turn 输入、items、usage、error、final response 与终态 |
| `messages_fts` + triggers | `SessionStore` 自动维护 | 消息全文搜索 | 可由 `messages` rebuild 的 FTS5 索引 |
| `message_embeddings` | `MessageEmbeddingStore` | Akasha、Wake 等语义检索 | 按消息和模型保存的向量；Akasha 重建必须复用这些已存向量，不得临时重算 |
| `message_embedding_migrations` | `MessageEmbeddingStore` | embedding 迁移 | 已导入 source 的幂等记录 |

**F-002：** `plugins.akasha.engine` 明确把 `sessions.db/messages` 标为 truth。正常会话持久化路径只 INSERT 新消息；现有 update/delete/session cascade 方法属于用户数据管理边界，不能由上下文裁切、重构、检索或保留期猜测调用。

**F-002A：** 含 `control_turn_id` 的 transcript 是一个不可拆分的用户数据管理单元。单消息和 generic batch 删除入口必须返回 `interaction_delete_required` 及 `control_turn_id`，由客户端显式转调 interaction 撤销；撤销前创建并验证不可覆盖的完整 SessionDB 快照，再在一个 SessionDB 事务中删除整组 U+A 与对应 `message_embeddings`。若 `last_consolidated` 位于该组内或组后，回退到组前消息边界；响应与日志报告旧/新游标及备份路径，其他消息、`seq` 高水位和附件保持不变。

**F-003：** FTS 在缺失或旧 tokenizer 时会从 `messages` rebuild。独立的 embedding 迁移可以显式生成新模型向量，但这不属于 Akasha 重建；Akasha 只能读取 sessions 中与目标模型匹配的已存向量，缺失或错配必须失败。`message_embeddings` 与完整历史一起受 `CTX-001` 保护，不能在 prompt 裁切中顺带删除。

### 7.2 `uploads/`

`AttachmentStore` 由 Telegram、QQ 和 Web Chat 共用，把收到或上传的原始字节写到 `<workspace>/uploads/`。消息的 `media` 字段保存文件路径，读取 prompt 时图片会再次从路径加载。

**F-004：** 当前没有找到 production garbage collector、引用计数或 session 删除时的附件级 cascade 实现。

**F-004A：** 产品语义已经确认：消息仍引用附件时，附件必须保持可读。当前实现尚未提供引用计数、孤儿判定和安全 GC；这些能力完成前禁止自动清理。

## 8. Markdown 记忆与语义记忆

### 8.1 当前活动 Markdown 与旧队列

| 文件 | 写入 owner | 当前用途 | 状态性质 |
|---|---|---|---|
| `memory/MEMORY.md` | ordinary `markdown_memory` plugin | 稳定用户档案，通过 ordered prompt event 进入 prompt | 人类可读长期事实 |
| `memory/SELF.md` | ordinary `markdown_memory` plugin | Akashic 自我认知，通过 ordered prompt event 进入 prompt | 人类可读长期事实 |
| `memory/VEDA.md` | 已安装 `prompt` 包 setup 只创建缺失文件；`persona.py` 是用户明确恢复 owner | React 链路与已安装插件按各自生命周期读取的人格真源 | 用户可维护的权威人格状态 |
| `memory/PENDING.md` / `PENDING.snapshot.md` | 仅 `markdown_memory` legacy migration 读取 | 升级前未迁移事实；在线不再写入 | 迁移完成前的历史输入 |
| `memory/RECENT_CONTEXT.md` | 旧安装遗留文件；新运行时无 writer/reader | 不再进入 prompt、proactive、Wake 或 Drift | 只由最后阶段 R06 带备份、校验并归档删除 |

Markdown plugin 还维护：

- `markdown-profile-writes.db`：每个文档独立保存 draft、before-image 和 applied receipt。
- `PENDING.retired.md`：保留 legacy PENDING 与 snapshot 的原始文本和文件边界。
- `consolidation_writes.db` 现在只由 compaction plugin 写 checkpoint receipt；Markdown 不共享写 owner。

**F-005：** 当前主线不创建或写入 `memory/HISTORY.md` 和 `memory/journal/`。compaction 只发布来源无关的 durable committed fact；Markdown plugin 只更新 MEMORY/SELF，Akasha 继续独立消费 completed transcript。旧 `_handbook/memory-markdown.md` 对五文件模型的说明已经过时，入口处已加警告。

### 8.2 `memory/memory2.db`（退役归档）

| 表 | 作用 | 当前性质 |
|---|---|---|
| `memory_items` | 结构化长期记忆、类型、摘要、source_ref、状态和 embedding | 该存储中的 canonical 事实 |
| `consolidation_events` | 同一 source_ref 最多摄入一次 | 幂等提交记录 |
| `memory_replacements` | supersede 前后的完整条目和关系 | 勘误与 undo 证据 |
| `vec_items` | sqlite-vec 加速 | 可由 `memory_items.embedding` 重建的索引 |

经典记忆插件已经删除；runtime 不再打开、导入或更新 `memory/memory2.db`。已有文件原样保留，
只作为可恢复历史归档，不参与 Akasha replay。

**F-006：** `memory_items` 不只是从原始消息确定性计算出的缓存。它包含模型提取、显式记忆、强化、supersede 和人工管理结果；只保留 `sessions.db` 不能证明能无损重建同一份 `memory2.db`。

### 8.3 `memory/akasha.db`

Akasha V2 保存 turn 指针、engram hub、有向关系、activation/plasticity 事件和因果上下文。宿主 adapter 与重建入口都只从 `sessions.db` 读取原始正文；Akasha sidecar 不充当事实来源。完整调用链见 [Akasha V2 在线与确定性重放设计](akasha-v2-runtime-migration.md)。

**F-007：** `akasha.db` 是由 `sessions.db/messages`、`sessions.db/message_embeddings`、固定算法和固定配置得到的派生图；`akasha-v2-index.db` 稀疏索引已退役，不再属于重建输入。重建复用已有 embedding，不调用 LLM，也不让模型重新解释历史；重建与在线学习共用同一个 `MessageConsumer`，不存在第二份重建实现。旧 `akasha_graph_snapshot.json` 和私有图 Dashboard 已退出 V2 运行时接口；Inspector 只读查询该 sidecar，不生成第二份快照，也不拥有保留或删除权限。

**F-007A：** 同一份 messages、匹配的 message embeddings、算法和配置必须得到可复现的图。算法与配置要作为重建输入固定；改变它们属于显式图迁移，不是同输入重建。

**F-007B：** 重建入口在建立恢复点后按同一学习规则重放，并把结果一次原子替换。缺少固定向量的单个 turn 不学习，但必须在消费状态里写入明确的跳过记事（`consumption.skipped`，含原因），并在重建报告中给出跳过数；内容 hash 不匹配、模型/维度不匹配、非有限或零向量仍然 fail-loud。声明 `effects.post_commit=suppress` 的 Turn、双方都为空的纯媒体 Turn，以及没有正文输入的 Turn 不属于学习输入。

**F-007C：** Akasha 启用时，interaction 撤销由 Akasha owner 先以 source-event gate 排空已开始的 `TurnCommitted` embedding + staging，再封住在线 query/commit，调用只允许删除目标 interaction 的 SessionStore 回调，递增 source generation、清除所有基于旧图节点生成的 pending ticket，并从剩余 canonical source 生成完整 sidecar 候选。候选按 index→memory 发布；两文件之间的崩溃窗口在下次启动通过 source/index 或 index/memory 身份失配触发确定性重建。删除已提交但重建失败时，运行时保持 fail-loud，不得继续提供旧 turn 节点；等待删除期间才开始的 source event 必须因 generation 失配而失效，不能重新写回 embedding。

## 9. 主动流程、Wake、Drift 与调度

### 9.1 `proactive.db`

H3 前的 `ProactiveStateStore` 由 `bootstrap/proactive.py` 构造并保存以下表；H3 后生产 runtime 不再实例化 writer，H2 只读 decoder/inventory 继续解释旧库：

- `deliveries`：按 session 和 delivery key 去重的已发送时间。
- `session_state`：last tick、delivery、drift、context-only 等 session 级时间状态。
- `context_only_timestamps`：频率限制窗口。
- `tick_log`：一次 proactive tick 的 gate、候选、选择、发送和 effect 摘要。
- `tick_step_log`：tick 内阶段级输入输出和错误审计。

**F-008：** 这个库同时含“防止重复外部发送的运行连续性”和“诊断审计”。把整个库当临时日志清空，会改变 dedupe、cooldown 和下一次主动行为。

### 9.2 `wake_proactive.db`

H3 前的 `WakeStateStore` 保存以下表；H3 后旧 writer 已删除，H2 只读 decoder 与 owner handoff 继续处理已有库：

- `wake_runs`、`wake_observations`：一次 wake 的调查、消息和输入证据；只用于历史读取。
- `reservoir_events`：未读/已消费 source event 与 embedding。
- `reservoir_quarantine`、`reservoir_tombstones`：无效输入的有界诊断连续性，以及成功 expire ACK 后防止相同 identity 重收的连续性。
- `hazard_state`：下一轮唤醒计算读取的压力与最近 wake 状态。
- `hazard_monitor`：Dashboard 和只读诊断消费的最近计算观测；runtime 下一轮不把它作为决策输入。
- `context_state`、`context_reevaluate_state`：外部上下文及重评节流。
- `drift_state`：每个 session 的 drift 计时与重复指纹。
- `pending_acknowledgements`：尚未成功回写外部 source 的 ack 队列。

**F-009：** 该库含 pending ack、tombstone、quarantine、消费状态、hazard/context 和计时器。
这些连续性表不是只影响 dashboard 的可丢弃缓存；丢失可能造成重复摄入、重复消费、漏 ack 或
行为时间线重置。`wake_runs`、`wake_observations` 与 `hazard_monitor` 可以走只读历史投影，但这不
授权物理删除原表或把其余表解释为历史。

### 9.3 `drift/drift.db`

`DriftStateStore` 保存：

- `runs`、`run_steps`：执行和工具步骤记录。
- `skill_continuum`：run count、last status、scratchpad 和 cursor。
- `skill_journal`：按 skill、entry type 和 key 记录的连续性日志。
- `global_note`、`self_state`：全局 note 和当前自我选择状态。

**F-010：** Drift runtime 依赖这些表在下一轮继续工作。对启用 Drift 的 workspace，它是工作流连续性状态，不是单纯可重建 trace。

### 9.4 `schedules.json` 与 `proactive_quota.json`

- `schedules.json` 由 `JobStore` 原子保存完整 `ScheduledJob` 集合。只有文件缺失能解释为空；JSON 或 schema 损坏会 fail-loud。当前 version 3：每个 job 记录目标会话、`action`（notify/run）与历史范围；读取 version 2 时在内存中换算，下一次提交写回（[0125](../decisions/0125-scheduler-runs-in-its-session.md)）。任务过程写在目标会话里，来源 `scheduler:<fire_key>`。
- `proactive_quota.json` 由 `QuotaStore` 保存每日窗口、已用次数和最后动作时间。损坏不会静默重置。

**F-011：** 两者都会决定重启后的外部行为。它们是体积很小但不能随意丢弃的操作状态。

### 9.5 EventMail、Wake attempt 与通用 delivery

- `plugin-data/eventmail-builtin/eventmail.sqlite3` 由 EventMail 插件拥有。`mail_envelopes` 与 `mail_transitions` 正常只追加；Content、Alert、Context 各有独立 source capability 和生命周期。三类查询 projection 允许由 EventMail 原位更新，但每次 Content 状态变化也会追加完整的 `projected` transition；四张 Content 查询表与 Alert/Context projection 都能从不可变流水确定性重建，不能反向改写 envelope。
- 安装迁移 `20260828_01_migrate_eventmail_state` 先在线备份旧 Content 与 Wake DB，再把旧 Content、Alert、Context 写入 EventMail 并核对 schema、状态和 SQLite integrity。发布成功后，旧 `content-builtin` 目录移入 migration backup，Wake DB 删除已迁移的 Alert/Context 表并升级为 v7；运行路径不再读取两套真源。恢复证据是 migration receipt、retired Content 完整目录和 Wake SQLite backup。
- `plugin-data/wake-builtin/wake.sqlite3` 保存 admission、seen Content、不可变 Content 初始质量、decision run 与 Timer attempt。`20260828_02_add_wake_content_scores` 先用 SQLite backup API 备份 v7，再移除失去语义的旧冷却时间并新增 v8 `content_scores(initial_score, semantic_interest, scored_at)`；现有 pending revision 由 runtime 首次维护时走普通一次评分路径补齐。每次真实 Timer fire 先追加 attempt，再读取 EventMail watermark；水位读取前可以是 `NULL`。`no_due`、`content_insufficient`、历史 `admission_rejected`、`shared`、`model_skip`、`deferred`、`cancelled_after_fire`、`failed` 都分别闭合并可由 Dashboard 查询。`cancelled_after_fire` 表示 Timer 已触发后取消，不能推断外部效果是否已经发生。新进程在领域恢复前把上一进程遗留的 `checking` 闭合为 failed，因为崩溃前可能已经越过 provider I/O。attempt 是运行诊断，不拥有三类 mail 正文。
- `runtime/deliveries/settlements.sqlite` 是旧持久投递留下的历史记录：通用 envelope、exact channel attempt/receipt、Session projection message id 和 opaque EventMail receipt。写入它的实现已删除，文件保留。
- Wake 是普通组合 owner：先让 Core 到 `projected`，再让 EventMail settle，最后把 EventMail 的稳定 receipt 交回 Core confirm。两库之间不宣称原子事务；任一崩溃窗口都只向前补尚未完成的一步。
- `rejected` 与 `failed` 是可观察终态，不自动重发、不投影 Session、不消费 Content。source-bound ACK 失败只保留 Content `delivered`，由该 source 的 `unsettled/ack` 窄口重试，不重做 Turn 或 provider delivery。

**F-012：** EventMail mail、Wake attempt、provider effect、Session message 和 delivery settlement 各有唯一 owner。候选 generation 不能移除仍被 `prepared/delivered/projected` ledger row 引用的 target service；`settled/rejected/failed` 不形成该发布 fence。

## 10. 插件数据与 Skill/MCP 能力发布

### 10.1 `plugin-data/`

每个插件的数据目录固定为 `<workspace>/plugin-data/<plugin>-<marketplace>/`。插件可以保存：

- `config.local.toml`：插件本地配置。
- `.kv.json`：`PluginKVStore` 的原子 JSON 状态。
- 插件自定义数据库、附件、游标或其他文件。

候选插件 generation 只能修改内存中的 KV staging；校验失败不写正式 `.kv.json`，commit
时只落盘实际发生过的修改。正式发布后，同一个 store 才转为受 generation fencing 约束的
直接写入。公开卸载由同一 Manager owner 按 manifest disable → selection CAS remove →
实际 Fiber/硬消费者/draining owner close → finalizer 的顺序执行；只有资源关闭后才删除全局
cache 和 manifest entry。finalizer 由当前 operation 通过 `complete_critical(asyncio.to_thread(...))`
等待，调用方取消或 deadline 不得截断真实线程或提前返回 removed；manifest、selection、Fiber、
draining、operation accepted/task 与 cache 实际存在性分别是可查询事实。它只返回 workspace data path，没有删除该目录。

**F-012：** plugin-data 与插件代码生命周期分离，当前卸载会保留数据。备份系统不能只列出已知内置文件；整个目录对 core 来说必须按 opaque plugin-owned state 处理。本轮尚未通过 T05 生产/测试验收，不能把上述实现描述当作已启用结论。

### 10.2 全局插件状态

| 路径 | owner | 性质 |
|---|---|---|
| `~/.akashic-plugin/manifest.toml` | `agent.plugins.manifest` | 已安装/启用 V3 插件的全局目录；只接受独立 plugin 条目 |
| `~/.akashic-plugin/cache/` | install/source resolver | 可通过安装源重新获取的插件代码缓存 |
| 外部插件 canonical source | 用户选择的源码仓库 | 开发资产，不等同于 cache，也不由 workspace 备份拥有 |

**F-013：** 修改外部插件必须定位 canonical source；直接备份或编辑 cache 不能替代源码仓库和安装清单。

V3 插件 artifact 同时可以交付 Skill 和 MCP：

1. 插件模块通过 `skill_roots`、`drift_skill_roots` 属性声明 Skill；MCP 同时写入 static
   manifest，并在 `apply` 中通过 `MCP_SERVERS.register(...)` 注册。
2. `plugin-install` 在 staging 中复制插件代码并准备 MCP runtime，完成后原子发布到全局 cache，再更新 manifest。
3. `PluginManager` 为候选 generation 准备 Skill/MCP catalog；readiness 失败时拒绝候选，旧 generation 继续服务。
4. generation 发布后，`PluginSkillLinker` 才把 active plugin 的 skill 同步成 workspace 软链接。

因此，Skill/MCP 的 canonical code 和声明属于插件 source；cache 是已安装版本，manifest 记录安装身份，workspace 只保存 plugin-data 和必要的运行投影。

#### 10.2.1 0024 stable/latest 实现（历史）

0071 的运行选择现由 `runtime/plugin-stable.json` 指向完整组合记录；启动只恢复该记录，
不自动续跑候选。安装 `.pointers.json` 不再决定运行版本，reload journal 只保留操作和外部资源恢复事实。
提交之前死亡使用旧选择，提交之后死亡使用新选择；数据解释由当前插件负责。

首次 selection 为 null 时，Manager 只把完成静态 identity、源码 compile、archive prepare 的成功 subset 交给同一
`PluginSelection.commit`；全失败也写入空组合选择。source-local 内容错误由 Manager 的进程内诊断 owner 保留，
不写数据库/schema，不产生第二 failed graph；共享 boundary 错误仍 fail-loud。metadata/watch scan、source 暂失和
重启 exact archive load 不因 load/scan 误清同一进程已有诊断；source diagnostic 是进程内投影，不承诺
跨重启保存或恢复未选 source 错误。只有同一 source 完整 prepare+compile replacement 成功后清除。watcher/SIGHUP
不自动安装未选 source，也不因暂失删除 selection；新增选择成员须显式 install，移除成员须显式
disable/uninstall，已选健康 source 的更新仍走既有受控 prepare/replacement/CAS 链。
正常不可变 archive 准备可能留下产物，首次 null 的 selection CAS 是未来运行会写入的持久选择；本开发未触碰正式 durable data，实际正式数据 delta=0，不等于产品运行无写入变化。
下面保留旧链路作为历史证据，不再作为当前选择或 attached child 授权协议。

**F-014（历史机制，已被 PLG-013、CTRL-003 与 [0902 V4](0902-reviewed-v4.md) 取代）：** 以下段落和表格保留旧版 owner、状态与恢复证据，不授权当前 runtime 创建 candidate/latest、晋升入口或删除旧数据。当前持久选择只归 `PluginSelection`，运行和清理事实归 live Root/Fiber/Scope。

[0024](../decisions/0024-plugin-self-validation-uses-stable-and-latest.md) 与 [0026](../decisions/0026-plugin-rollout-is-owned-by-the-parent-turn.md) 要求插件安装 artifact 按 source revision/tree digest 不可变保存；同一版本号的新 commit 不能覆盖 stable runtime 仍引用的代码。插件目录内的原子 `.pointers.json` 拥有 stable/latest artifact descriptor；`<workspace>/runtime/plugin-reloads.sqlite3` 拥有单一未决 candidate phase、install provenance、turn lineage 与 append-only phase journal。普通 turn 只读取 stable；只有 owner parent turn 创建的 attached programmatic child 自动读取匹配 latest。候选独占服务使用 `runtime/plugin-validation/<generation>/` 的 plugin-data 副本和临时端口，提交或丢弃后删除。清理义务持久化在 `plugin-reloads.sqlite3` 的 `candidate_validation_roots`；只有登记义务的原 Manager 实例在本进程经真实 dispose 清理成功才删目录销账。不同 Manager 或进程重启后的 pending 义务没有完整资源关闭回执，一律保留、不删目录、不结算指针，以 `candidate validation cleanup pending` 显式上报——**跨重启自动恢复被有意限制，需运维确认后处理**；不提供未经审计的 force-delete 入口。

该历史机制的状态变化记录为：

| 对象 | 正常增加 | 允许原位更新/逻辑终态 | 物理减少条件 | owner 与恢复证据 |
|---|---|---|---|---|
| 不可变 plugin artifact | 每个新的 source revision/tree digest 增加独立目录 | artifact 内容不原位更新；stable/latest 只改变引用 | 不再被 stable、latest、active lease、rollback/recovery source set 引用后，显式 GC 才可减少 | Plugin install owner；source commit/tree digest、artifact digest、manifest |
| stable/latest descriptor | install 追加 candidate/journal；首次初始化建立 stable | 单 writer 事务更新 pointer 与 candidate phase；既有 journal 不改写 | pointer 不以 DELETE 表达；journal retention 未定义前不得自动减少 | Runtime snapshot publisher；SQLite integrity、pointer identity、phase journal、lease set |
| programmatic validation session | 新 thread/turn/messages/tool items 正常 INSERT | turn 按控制状态机进入 terminal；session metadata 固定 memory policy | 只按既有用户 thread/session 删除协议减少 | Control + SessionStore；thread/turn read、tool items、memory write-set |

`plugin-install` 由当前 Gateway 的 runtime owner staged publish，并等待 `latest_ready`；`RuntimeSnapshotStore` 只允许显式 selector 租用 latest，普通 turn 默认 stable。promote/discard 通过 pointer、journal 和 snapshot lease 收敛。安装成功只证明候选 ready，仍必须用 programmatic child 的 snapshot identity、SessionDB/tool trace 和领域 oracle 证明行为有效。

#### 10.2.2 单图安装与停止期指定回退

当前 durable 运行输入只由 `PluginSelection` 提交，live Root/Fiber/Scope 拥有运行与
清理。外置插件的意图是指针与 workspace patch；selection 是上次应用的投影，启动按
[0121](../decisions/0121-plugin-install-settles-from-disk.md) 以磁盘为准修正外置输入。
历史不等指针对仍不自动结算。

| 对象 / owner | 正常增加与允许更新 | 逻辑终态与物理减少 | 恢复证据 |
|---|---|---|---|
| `plugin_updates` / 原安装 owner | 安装先登记原完整指针对、启用项和新 artifact；完成后提交同一行 | 孤立 armed 行在启动或下一安装时按指针确切值写成 rolled_back 或 committed；无自动删行协议 | exact update_id、指针文件确切值、回读后的终态 |
| `.pointers.json`、patch 目标行 / 原安装 owner | 指针原子替换是安装的唯一提交点；提交后补写同一安装的启用行 | 提交点之前中断不改文件；其他项不变 | 指针字节与候选/原值对照 |
| `reload_transactions`、`reload_events` / ReloadJournal | 真实 generation 清理失败登记原 generation/动作；同一资源实际关闭后写 recovered 与清理回执 | 写回执失败保留原 draining owner 供重试；普通重构、安装结算无删行权 | exact tx/plugin/generation/resource 与真实物理关闭；不能用相等指针猜成功 |
| Root、artifact、plugin-data / 各原 owner | 启动修正只换外置输入引用，一次 CAS | 不删除 artifact 与 plugin-data；卸载未完成的 cache 由再次卸载清理 | 完整 Root ref、code 路径与数据保留对照 |

回到旧版本是显式安装旧版本的普通安装，不另设停机回退命令。

### 10.3 MCP 的唯一插件路径

- static manifest 声明 import-free admission identity；V3 `apply` 通过 `MCP_SERVERS.register(...)`
  注册 Fiber-owned runtime；generation readiness 要求两份声明逐字段一致。
- 旧 `mcp/servers/*.toml`、`WorkspaceMcpAdmin` 和 `WorkspaceMcpWatcher` 已删除；MCP 声明只由插件静态 manifest 进入 Root registry 与 generation host。
- 不再存在 workspace 直装读取或兼容 owner；既有惰性目录只按显式备份清理协议处理。

### 10.4 `skills/` 与 `drift/skills/`

2026-10-06 对账：Skill 来源是分层 Provider（[0091](../decisions/0091-skill-sources-are-layered-providers.md)），
`<workspace>/skills` 覆盖 `~/.akashic/skills` 覆盖插件随包资产；本地目录不再需要封装成插件。
`PluginSkillLinker` 与 skill-files 归档已删除（[0094](../decisions/0094-plugin-runtime-uses-installed-files.md)），
读取时热解析，不保留历史资源树。本地来源目录的探测状态经 `inspection/skills.list`
的 `sources` 字段投影：不存在、不是目录、不可读都可见，不再静默跳过。历史手工目录、
软链接和 ownership journal 保留，不自动减少。

以下保留旧协议原文作历史事实，不授权当前行为：

1. `PluginSkillLinker` 根据 active plugin generation 创建的软链接（已删除）。
2. 手工创建的真实目录被旧 loader 读取（现已是正式的 workspace 本地来源）。

**F-014（历史，已被 0091 与 0094 取代）：** 新 Skill 和 Drift skill 必须装进插件，由插件 source 持有正文。备份和迁移应记录插件 manifest/source，并在恢复后重建 workspace 软链接，不能把链接目标复制成 workspace 内的普通目录。

**G-004A（历史，已被 0091 取代）：** 仓库仍有手工 skill 创建与加载路径。后续迁移需要先把现存真实目录封装成插件，再收窄 loader 和写入工具；直接删除目录会丢失尚未迁移的能力。

### 10.5 `memes/manifest.json`

`init_workspace` 会创建 `{"categories": {}}`。canonical `meme` 插件把
`<workspace>/memes` 作为产品级共享素材根：运行时按 manifest mtime 重载类别，Skill 与
Dashboard 可按显式用户操作增改 manifest、类别目录和图片。它不是插件私有 data root，
也不能因卸载插件而删除。

v3 candidate 通过插件声明的 `workspace_roots = ("memes",)` 获得隔离副本；candidate
listener 与 Dashboard 读写同一副本，discard 不改正式素材，promotion 后 formal Root 才解析
正式目录。正常增改由 Meme 插件和 `meme-manage` Skill 拥有；物理删除只允许明确的用户
管理动作，并以目录备份、manifest/content hash 与恢复读取为证据。

## 11. 配置、凭据与控制面

### 11.1 主配置和凭据

- `config.toml` 通常位于仓库根并被 `.gitignore` 排除，也可通过 `--config` 指向其他位置。模型迁移后它保存 runtime、channel、memory、proactive 等静态设置；动态 connection/model/role 由 workspace `model-registry.sqlite3` 保存。
- `model-registry.sqlite3` 保存 Provider connection 的 Base URL 与 credential payload、模型能力快照、角色绑定和 revision。它及其备份属于 secret；普通模型选择只改该库，不改 `config.toml`；每个完整执行在入口读取 revision 并冻结整组角色。
- `sessions.db/sessions.metadata.model_selection` 保存单个会话固定的 model ref 与 reasoning effort；它跨重启保留但不复制 Provider 凭据或能力，实际执行仍从开始时取得的 registry generation 解析。
- `~/.akashic/auth.json` 继续由 JSON 兼容 owner 以 0600 权限维护。模型 Yoyo 从中复制当前 workspace 引用的 credential，但不删除旧值；迁移后模型设置、Codex refresh 和 runtime 请求只读写 workspace 模型库。

两者都是恢复运行所需配置，但不能直接提交到 Git 或写入普通诊断文档。

### 11.2 控制面文件

| 路径 | 代码事实 | 恢复意义 |
|---|---|---|
| `.app-server-token` | workspace loopback TCP 控制认证，0600 | secret；可重新生成会改变现有控制客户端凭据 |
| `.instance.lock` | 文件可常驻，内核 flock 才是真 owner | 不应把文件存在当运行中，也不应从快照恢复 owner |
| `.supervisor.lock` | supervisor flock 与诊断 PID | 临时运行控制 |
| `.supervisor.pid` | 当前 supervisor PID，停止时清理 | 临时运行控制 |
| `.runtime-ready.json` | 当前 boot ID、PID 和 ready 状态 | 只属于当前启动，停止时清理 |
| `akashic.sock` | Unix 控制 socket | 进程端点，不能从备份恢复 |

**F-015：** lock、PID、readiness 和 socket 即使落在磁盘，也不属于可恢复业务状态。`.app-server-token` 是例外：它是持久 secret，但恢复策略要与控制客户端配对设计。
发行恢复按上述精确 owner 路径排除运行控制文件；插件私有目录里同名的普通文件不因此丢失。
SQLite 逻辑备份覆盖已提交 WAL 页，只有已核对 SQLite base 的 `-wal`/`-shm` 单独留作 forensic
copy；其他同后缀文件仍是 opaque plugin-data，按字节恢复到隔离 state。

## 12. 诊断、审计和临时产物

| 路径 | writer | 当前用途 |
|---|---|---|
| `plugin-data/default_memory-builtin/*` | 退役经典插件遗留归档 | runtime 和 Dashboard 均不再读取 | 不自动删除 operator 历史文件 |
| `memory/spawn_trace.jsonl` | subagent manager | spawn 决策与完成 trace |
| `memory/proactive_*_trace.jsonl` | proactive loop | 配置和频率决策 trace |
| `subagent-runs/<job-id>/` | background subagent | 隔离的子任务报告和脚本产物 |
| `/tmp/akashic-llm-payloads/` | provider，可配置启用 | 完整 LLM 请求快照；跨进程互斥写入，按最旧优先轮转，最多保留 16 份且合计不超过 64 MiB；单份超过 64 MiB 时明确报警并拒绝落盘 |
| `/tmp/akashic-exec-*.log` | shell execution manager | 完整命令输出诊断日志；无截断终态、显式 stop、容量回收或 runtime shutdown 时删除，工具结果发生省略时保留并返回路径；不进入 SessionDB，也没有跨 runtime 恢复语义 |

这些文件可能包含用户原文、工具参数、检索记忆、路径或模型 payload。它们对事故取证有价值；LLM 请求快照已由 provider 执行数量和容量轮转，`/tmp/akashic-last-llm-payload.json` 与最新快照共享 inode，不重复占用空间。其他诊断文件仍没有统一 retention、脱敏、容量或备份策略。

**G-005：** 诊断证据的最低保留期、隐私边界和容量上限尚未形成项目级合同。确认前不能把它们提升为永久记忆，也不能在事故调查中默认它们一定存在。

### 12.1 Observe 的投影回执

Message 重构后的 Observe 从 Turn、Models、Akasha 和 Markdown 的窄读取口建立诊断投影。
`observe.db/projection_receipts(domain, identity)` 由 Observe 单一 SQLite writer 与对应诊断行同事务追加；
旧的 keyed 诊断行在打开数据库时补齐回执。回执不原位改写、不逻辑失效，也不随 trace retention 删除；
目前没有自动减少协议。它证明该来源事实已经消费，避免旧 Akasha trace 在 90 天清理后被重扫写回。
Markdown `memory_writes` 保持无自动 retention。回执与 trace 一起包含在 Observe 数据库备份中；
恢复需核对 SQLite 完整性、旧行回执回填，以及 trace 清理后重扫不复活。
投影提交必须等到事务确认；写入失败向提交方报告，后续重扫重试，同一 writer 继续处理其余任务。

## 13. 当前恢复机制与缺口

### 13.1 已存在的局部机制

- Markdown plugin 在 `markdown-profile-writes.db` 中按文档保存 before-image、draft 和 applied receipt，并在启动时前向恢复。
  `markdown-profile-update.lock` 只串行一次完整更新（选源、模型、提交或启动初始化/恢复）；既有 `markdown-profile.lock` 只保护两份文件的快照读取与安装。writer 总按 update → profile 的顺序取锁，模型等待只持 update，普通回复因此可以读取完整旧档案。两把锁只协调并发，不保存档案事实，不算初始态的持久业务数据。旧文件及 v2 回执不迁移、不减少。

  ```text
  ┌ 更新锁：同一时刻只有一次档案更新 ────────────────────┐
  │ 文件锁：读旧档案 → 释放 → 模型分批生成 → 文件锁：提交 │
  └─────────────────────────────────────────────────────┘
                          ↑
              普通回复在生成期间读取旧档案
  ```

  学习请求按完整 Turn 的切点分批；历史迁入消息只展示原文正文与已校验的出处角色，不重复投送原始 provider extra 和工具回放。原 Message、摘要来源与学习资格保持不变。模型只返回新增条目的文档、章节、单行正文和实际消息 ID；Markdown owner 保留既有档案，从同一条目生成完整 v2 草稿与证据表，不让模型重复抄写整份档案或改写旧事实。每批以当前内存草稿继续，全部批次及来源证据通过后才交给原 writer；失败或取消不写中间档案、不推进 receipt。单个完整 Turn 可以超过 32k token 的批次目标，但不能超过模型窗口预算；无法容纳时明确失败，不裁切原文。新增条目和模型推理共用输出预算，沿模型声明的生成上限；能力未知时交给 provider 默认值。模型草稿不满足格式或证据合同时，同一批原文与 before-image 只修正一次；连续不合格交回 follower 延时重试。持久草稿损坏和原文解析错误仍明确失败，不转换成模型重试。
- PENDING 与 PENDING.snapshot 只由一次 legacy migration 读取；原始 bytes/digest 先进入 immutable receipt，并归档到 PENDING.retired 后才清空旧文件。
- MCP 声明修改前创建历史备份，发布失败自动回滚。
- 凭据覆盖前保留一个固定名称备份。
- 插件 cache 激活使用 staging、backup 和目录原子替换，失败回滚当前安装事务。
- Akasha rebuild 脚本会备份旧 sidecar。
- `scripts/rolling_backup.py` 支持普通文件复制、SQLite online backup、`integrity_check`、manifest、临时目录原子发布和成功后 prune。

### 13.2 已确认缺口

1. 仓库只有通用 `rolling_backup.example.toml`，没有 Akashic workspace 的正式 source manifest。
2. 通用脚本现在支持普通文件、SQLite online backup 和拒绝 symlink 的目录树快照，并以 relative path、mode、size、SHA-256 manifest 支持隔离恢复；但仍没有 Akashic workspace 的正式 source manifest，也没有把插件 manifest/source 作为 companion 安装状态恢复。
3. 当前快照 manifest 不记录 workspace 选择、应用 commit、schema/插件版本、主配置位置或全局状态位置。
4. 没有一条仓库内工作流证明同一份快照能在隔离 workspace 恢复并通过应用级只读 smoke。
5. SQLite 分别 backup 时，每个文件内部一致，但多个数据库与普通文件之间没有全局事务时点。
6. 备份范围没有明确包含或排除 `.app-server-token`、diagnostic traces、旧或非模型全局凭据和全局插件 manifest。
7. 旧 `mcp/servers/*.toml` runtime 已物理删除；正式 workspace 若仍有惰性历史目录，需要在备份和内容盘点后单独清理。
8. 通用 rolling backup 尚不能把 WebUI publication DB 与它引用的 blobs 作为同一一致性 source；首版 publisher 必须至少导出可审阅 reachable manifest，并在发布正式资源前完成隔离恢复 smoke。

这些缺口正是 `BAK-001` 和 `NOW.md` 中恢复演练事项尚未完成的部分。

## 14. 设计意图确认记录与剩余推断

INT-001～INT-008 和 INT-011 已由花月哥哥确认，其中长期语义已经提升为 projectneed 条款。其余条目仍是 inference；未确认前不能写入删除器、迁移器或自动备份排除规则。

### INT-001 Workspace 是主要运行工作区 — 已确认

确认内容：显式 workspace 保存 Akashic 的主要运行文件，是会话、记忆、附件、调度、自主流程、模型 connection/credential 和 plugin-data 的主要备份/迁移单元。主配置、旧或非模型全局凭据、插件 manifest/cache 和外部 plugin source 是明确的 companion state。

已提升条款：WSP-001、WSP-004。迁移工具以 workspace 为主体，同时生成 global companion manifest，不再散落猜路径。

### INT-002 `sessions.db/messages` 是对话唯一原始事实源 — 已确认

确认内容：prompt history、runtime history view、FTS、embedding、Akasha 和 dashboard 都只能读取或投影消息。正常收发只追加原始消息；只有用户主动撤销消息或删除会话时，独立数据管理命令才能减少原始消息。

已提升条款：SES-003、SES-005。任何 context/refactor 的 protected write set 永久禁止 `DELETE/UPDATE messages`；用户撤销/删除操作必须单独声明 change intent、目标、cascade、备份和审计。

剩余未知：当前 `update_message` 是否是要保留的用户编辑语义；如果保留，它是只追加合同的另一个显式例外，还是应该改成追加 correction/revision。`turns` 是否也属于用户必须长期保留的审计事实，还是允许独立 retention 的运行记录？这些问题都不影响正常收发只追加的合同。

### INT-003 Markdown 四文件有不同耐久等级 — 已确认

确认内容：`MEMORY.md` 与 `SELF.md` 是人类可读长期档案；0052 已把 `PENDING.md` 改为只读的升级遗留输入，迁移 receipt 与 `PENDING.retired.md` 发布前必须保留原始内容；旧的近期摘要投影已退役。

已提升条款：MEM-001～MEM-004、MEM-008。备份和 oracle 分别验证档案事实、legacy 队列恰好一次与 recent projection 可重建性，不再把这些文件统一叫“memory cache”。

### INT-004 `memory2.db` 是独立长期记忆库 — 已确认

确认内容：`memory2.db` 包含模型提取、显式记忆、强化、替换历史和人工管理结果，是不可由 Markdown 或 `sessions.db` 无损替代的长期状态。

已提升条款：MEM-005、MEM-008。`memory2.db` 进入最高备份级别；`vec_items` 可以重建，但整库不能按“向量缓存”排除。

### INT-005 Akasha 两个 V2 sidecar 是确定性派生状态 — 已确认

确认内容：Akasha 使用固定算法读取 `sessions.db/messages` 和已有 `message_embeddings` 重建，不引入 LLM 重新解释历史。算法和配置固定时，同一输入必须产生可复现的图。

已提升条款：MEM-009。常规备份可以选择重建 Akasha，但必须检测全部 embedding 命中并验证 parity；缺失时不能生成残缺图后报告成功。

### INT-006 主动、Wake 和 Drift 数据属于运行连续性 — 已确认

确认内容：delivery dedupe、pending ack、reservoir consumption、hazard timer、Drift cursor 和 journal 都影响下一次真实外部行为，启用相关功能时必须随 workspace 恢复。

已提升条款：PRO-002。不能把 `proactive.db`、`wake_proactive.db` 和 `drift.db` 全部按日志清理；审计表与行为状态表分别制定 retention。

### INT-007 plugin-data 默认保留并跨卸载复用 — 已确认

确认内容：普通卸载只删除代码 cache、manifest entry 和能力投影，保留 data path；Message、附件、
历史 binding、归档、Delivery/journal 历史与凭据也不随代码卸载删除；这是用户数据保护语义。

已提升条款：PLG-010。卸载 UI/CLI 明确区分“卸载代码”和“连同数据永久删除”；后者需要单独确认和备份。

### INT-008 附件是会话引用的用户数据 — 已确认

确认内容：只要消息仍引用附件，附件就必须可读；清理从完整引用关系和显式 retention 出发，不能按目录年龄或 prompt 是否使用判断。

已提升条款：SES-006。后续补引用扫描、孤儿判定、dry-run、备份和 cascade 语义；在此之前不做自动 GC。

### INT-009 调度和 quota 是小体积 canonical 操作状态

推断：`schedules.json` 与 `proactive_quota.json` 决定重启后会不会执行或发送，损坏和缺失必须与空状态区分。

确认后的影响：二者进入默认备份；恢复 smoke 要验证任务和 quota 窗口，而不是只检查文件存在。

### INT-010 配置与 secret 属于恢复集合，但不属于 Git 文档

推断：`config.toml`、plugin config、MCP env、auth store 和 app-server token 要有受保护备份渠道；项目工作手册只记录位置和 schema，不复制值。

确认后的影响：备份 manifest 支持 secret 分类、权限保持和脱敏清单，文档检查禁止泄露值。

### INT-011 Skill 和 MCP 通过插件安装 — 已确认

确认内容：Skill、Drift skill 和 MCP 都由 V3 插件 artifact 声明和安装。插件 source 持有能力正文，cache 保存已安装版本与 MCP runtime，manifest 记录安装身份；workspace skill 软链接只是 active generation 的投影，plugin-data 继续留在主要 workspace。

已提升条款：PLG-009。`mcp/servers/*.toml` 直装通道已删除；恢复根据插件 manifest/source 重装能力并重建投影，不复制历史目录或链接目标。

### INT-012 诊断数据需要有界保留，不自动进入长期记忆

推断：recall、spawn、proactive 和 payload trace 用于问责，但不是产品事实源；应该按隐私和事故窗口设置 retention，而不是永久注入 prompt。

确认后的影响：新增统一 trace policy、容量/时间上限和事故冻结机制；不会从 trace 自动写 MEMORY。

### INT-013 控制文件不进入业务恢复

推断：PID、lock、readiness 和 socket 在新环境必须重建；`.app-server-token` 作为 secret 单独处理，不能和这些临时文件一起粗暴排除。

确认后的影响：restore 明确删除陈旧控制端点，再决定恢复或轮换 token。

### INT-014 项目需要一份可执行的完整备份合同

推断：当前通用脚本是机制，不是 Akashic 的备份范围。项目最终需要一份版本化 source classification、外部 secret 配置、目录快照能力和隔离恢复 smoke。

确认后的影响：下一阶段先把本地图转换成机器可读 manifest，再扩展目录一致性快照和恢复验证；不能只往示例配置里手工多写几个路径。

## 15. 当前备份与恢复分层

| 标签与级别 | 对象 | 当前合同 |
|---|---|---|
| **C · P0 原始事实与固定重建输入** | `sessions.db`（含 messages 与 message_embeddings）、`memory2.db`、MEMORY/SELF/PENDING、plugin-data、uploads | 不允许因缓存、裁切或重构丢失；Akasha 重建复用已存向量 |
| **I · 待确认默认恢复集** | `schedules.json`、主配置、auth store、app-server token | INT-009/INT-010 尚未确认；当前只能在任务合同中显式选择并保护，不能写入默认 machine manifest |
| **C · P1 行为连续性** | `proactive.db`、`wake_proactive.db`、`drift.db`、PROACTIVE_CONTEXT、consolidation idempotency | 启用对应能力时，恢复后不重复发送、不漏 ack、不丢工作流游标 |
| **I · quota 恢复策略** | `proactive_quota.json` | INT-009 尚未确认；是否进入默认恢复集、是否只恢复当前窗口仍是 U |
| **C · P2 可重建派生** | Akasha V2 sidecar、FTS、plugin Skill/MCP catalog、workspace skill links | 允许从固定输入或插件安装清单显式重建，但要有版本与 parity 证据 |
| **C · Companion 安装状态** | 插件 manifest、安装源与版本；cache 可从 source 重装 | 恢复后重新准备 Skill/MCP runtime 并发布同一能力集合 |
| **I · P3 诊断证据** | recall/spawn/proactive traces、subagent-runs | INT-012 尚未确认；保留期、事故冻结、隐私与容量策略均不能从本表推导 |
| **F + U · 运行控制** | PID、locks、readiness、socket、临时 shell/payload 文件；app-server token 除外 | 前五类由新进程重建是代码事实；token 是持久 secret，其恢复或轮换仍按 INT-013 等待确认 |

这里的分层是恢复优先级，不是任意删除权限。特别是 FTS 和 embeddings 位于 `sessions.db` 内，SQLite 备份会自然包含它们；没有必要为了减小备份而在线拆库或删表。

## 16. 请维护者确认的最小问题集

1. 当前 dashboard 的 `update_message` 是否应继续原位改写旧消息，还是改为追加 correction/revision，保持物理 append-only？
2. `sessions.db/turns` 是否和 messages 一样永久保留，还是允许单独 retention？
3. `schedules.json` 与 quota 是否都进入默认恢复集；quota 是否允许只恢复当前窗口？
4. `config.toml`、auth store 和 app-server token 是否进入加密/受权限保护的 companion backup，而不是普通 workspace 快照？
5. 诊断 traces 希望保留多久；发生事故时是否需要冻结防 prune？
6. `memes/manifest.json` 是待恢复功能还是可以正式废弃的旧接口？
7. 是否同意下一步把本地图转成机器可读 manifest，并补目录快照与隔离 restore smoke？

确认后的结论再进入 `projectneed.md` 或新的 accepted 决策。不同意的条目保留在本文件并标记 rejected/更正理由，不用删除历史推理。


## Message 插件栈第 06 层：代码归档与耐久绑定

此节是 `0902-reviewed-v4.md` 第 06 层的新增事实边界；最终业务消费者在后续层一次切换。

| 对象 | 正常增加及 owner | 原位更新 / 逻辑失效 | 物理减少与恢复证据 |
|---|---|---|---|
| `runtime/plugin-archives/<hash>/` 与 `<hash>.json` | PluginArchive 在导入前固定代码树；随后增加配置/依赖闭包 descriptor。发布时按复制内容命名并 fsync；新归档不再写无消费者的文件索引 | 已发布文件不原位改写；读取按 PLG-002 执行，缺失或结构错误明确失败。当前 generation 退役不使归档失效 | 没有自动 GC。只清理本次尚未发布的 `.pending-*`；整目录备份保留代码、manifest、requirements、配置投影及旧文件索引，不包含运行环境或 plugin-data |
| `sessions.db/bindings` | Bindings 在真实 lease 内追加不可变 descriptor；表由第 03 层 yoyo 创建 | 同 ID 同内容幂等，不允许覆盖；它不拥有业务执行终态 | 提交 Message/receipt 失败可留下未引用 row，作为恢复材料保留。无自动减少；使用 Session DB 原生备份恢复 |
| `sessions.db/message_bindings` | Message writer 在正文同一事务追加引用 | 引用不可原位替换；正常日志只追加 | 只能随明确的消息/会话管理减少，不级联删除归档或 binding descriptor |

候选验证只在已选 candidate snapshot 中装配独立 Root，不调用正式启动事件，也不接入当前会话、调度或发送 owner。binding 的旧 `root_ref`/component descriptor 只保留 provenance；不为普通执行或验证复活历史 Root，归档也不拥有迁移、删除或回滚正式 plugin-data 的权限。第 06 层使用新增文件目录和既有 SQL schema，没有新增 yoyo；本任务的正式 workspace 未被改写。

T-1d7e36 的 production/test review 未通过；T-5c7b99 的 production `manager.py`/runtime catalog P1-P4 已静态接受
并冻结，T-11ad0b R2 仍不接受，T-b6731d R3 仅返修 7 个测试/文档路径，未改持久化边界。`generation.load_error` 与 `cleanup_pending` 仍只是
进程内事实，不是本表的新持久对象：前者只由当前 generation 持有原始 pre-Fiber 错误，后者只由
`active_generations` 与现有 `draining_generations` 中的同一对象身份推导，并额外投影当前 `archive_ref/state`。
没有 durable writer、数据库列、schema、migration 或新的 reduction；source/cache/archive/history、selection/journal、
Message、descriptor、`root_ref`、metadata、credentials 与正式 durable data 均不变。清理失败继续由现有
generation/cleanup owner 保留，显式 retry 才推进，不把内存投影写成已持久化回执。T-830fd2 已实现 B 的
source resolver/secondary compile 分类、同进程 source-error 清除和 repaired-unselected 禁止自动安装；source disappearance
保留“不自动停用”的推荐语义。实现待主审与独立只读 review，行为测试未运行。


## Message 插件栈第 07 层：固定 Python 环境

这是新增恢复材料，不是插件数据快照；行为合同见设计第 18.4 节。Tool receipt 复用第 05 层 `owner_records`，不新增 SQL 表。

| 对象 | 正常增加及 owner | 原位更新 / 逻辑失效 | 物理减少与恢复证据 |
|---|---|---|---|
| `runtime/plugin-python-environments/<uuid>/` | 安装 owner 在最终路径创建每个 runtime 的 `.venv`；有依赖时先复制固定代码到 `source/`，供本地构建或 editable 安装使用 | 发布后不改写；运行时读取按 PLG-002 执行，材料缺失明确失败 | 只清理本次尚未发布 descriptor 的新 UUID；发布后没有自动 GC。恢复须保留整个目录和原最终路径，不能只复制包或移动 venv |
| 同目录 `<input-hash>.ref` | 安装 owner 以原子 hardlink 固定首次解析的环境 descriptor 引用并 fsync | 已发布引用不覆盖；并发重复准备读取胜出的引用 | 没有自动减少；并发已发布但未获引用的环境也保留，不能由 cache 卸载清理 |
| `runtime/plugin-archives/<hash>.json` 环境 descriptor v1 | 安装 owner 在环境准备完成后增加，记录相对 UUID 与安装输入；新记录不再保存 requirements、解释器或环境树摘要 | 不可变；读取只使用版本和相对 UUID。旧记录的摘要字段作为历史材料保留，不改写 | 无自动减少；与环境目录、代码归档一起备份。不自动下载替代品，实际解释器执行错误明确失败 |
| cache 内 `.akashic-python-environment` | 安装流程写入 runtime root 到环境引用的映射并 fsync；缺少引用的旧安装须显式重装，发布新 artifact 后切换安装指针 | 已发布 artifact 不原位补写或改写；该文件不属于插件代码 hash | 显式卸载可以删除代码 cache 中的映射，但不删除被引用环境。环境引用同时固定在 component descriptor 中，历史 binding 不依赖 cache |
| component descriptor v2 的 `python_environments` | PluginManager 在固定组件时保存每个 runtime 的引用；空 requirements 的源码插件可由同一个环境 owner 准备 | 不可变；装配 Root 不打开环境，只有实际目标打开时才读取所需引用 | 无自动减少。第 06 层临时 v1 尚未上线，v2 直接拒绝它，无生产数据转换；正式旧安装按显式重装处理 |

环境发布失败与材料丢失都必须能区分；读取路径不 mkdir、不 pip、不改写引用。环境协议依赖同一 POSIX 主机的基础 Python，不能替代操作系统、动态库与凭据的恢复合同。当前没有更换宿主后的自动迁移或 GC 协议。Workload 借用只保存内存 token；原 Workload owner 仍拥有控制面与持久状态，不复制容器数据或环境。调用 scope 清理失败只保留现有 host 的内存 owner/tombstone；公开查询与重试不另存业务或 reload 事务。监督进程的 boot 身份仍由 guardian 扫除残留子进程，历史资源不得触发正式插件指针恢复。所有验证使用一次性 workspace，正式数据未改写。


### 当前候选普通调用的数据边界（0071）

本节覆盖下文历史第 09 层的数据复制方案。安装、候选编译与普通 latest 调用
不再读取正式 MessageLog 的历史 binding，也不复制正式消息、图、附件或 plugin-data。
插件专用 TOML 与 `validation.exclude_data_paths` 已退役，不能据此恢复全目录复制。
固定组件归档及配置仍由各输入 owner 校验。按 PLG-001 与 0071 的后续勘误，
普通 latest 调用默认由模型 owner 提供已有设置和凭据；不要求独立模型账号，
也不把这一接续扩成 Core 的业务库复制机制。实际模型请求及凭据刷新归模型 owner。

| 对象 | 增加、原位更新与 owner | 失效、减少与恢复证据 |
|---|---|---|
| 隔离调用目录与库 | 一次调用创建空数据环境；实际 Message、Artifact、接纳、入站与身份 owner 只操作自己的库，插件初始化自己的数据 | 退出关闭连接与资源，不删除目录；失败保留原宿主及租约，没有自动 GC。目录、固定组件引用与原 update 提供证据 |
| 原安装及普通调用请求 | plugin_update 的 owner_records 保存原请求；实际消息与 ToolResult 按消息合同追加 | 未知结果不授权重跑；不自动减少请求或正文。完整原消息库保留请求与结果 |
| 正式业务数据 | 本层不复制、迁移或回滚；新正式插件负责解释既有数据 | 代码选择回退不减少或恢复数据；数据恢复须由该 owner 按显式授权执行 |
| Models 设置与凭据 | 普通 latest 的新 models/driver 读取原模型 owner 的连接、角色和参数；token refresh 沿原 credential owner 的锁、事务与写前备份原位更新，revision 不变 | 不复制、不删除；revert 不恢复可能已失效的旧 token。设置位置只在调用 Root 内引用，不写入 journal |
| latest 模型调用账 | 新 models owner 在该次独立环境增加并结算 model_calls，不混入正式调用账 | 关闭连接与 Scope 不删除证据，无自动 GC |
| stable 与更新 journal | selection 独占完整提交；journal 保存实际候选、授权撤销及发布证据 | 正常更新不删除历史证据；提交未知保留实际 owner，不以旧内存指针假装回滚 |

程序所需样本由知道数据格式的 owner 明确准备；空库上的正常调用不证明历史业务数据兼容。
详见 [latest 普通调用](plugin-latest-programmatic.md) 与 [Channel 资源归属](channel-resource-ownership.md)。
本次只有源码和静态检查，没有执行正式数据操作、测试或故障恢复实验。

### 第 09 层候选业务验证的持久证据（历史，已由 0071 替代）

候选业务验证另在 `runtime/plugin-update-validation/<id>/workspace/` 保存一次运行的独立证据。PluginManager 先从正式 MessageLog 读取一次 binding，并只读扫描正式 archive 中的 manifest；旧 manifest 的 credential/exclude 声明与 current manifest 在 current data 首次复制前合并生效。随后只复制实际候选 snapshot 的固定代码、descriptor、声明的 plugin-data 与 workspace 数据（含图）；SQLite 不复制 WAL/SHM。图与其他 workspace 复制完成后，PluginManager 只用 MessageLog 原生 backup 一次固定已提交的 `sessions.db`，再由独立 MessageLog 与 ArtifactStore 打开。这样复制期间追加的 Message 也覆盖图已有引用。旧 binding 的 root/component descriptor 仍从正式 archive 保存为 provenance，但旧组件代码、plugin-data 和 workspace 不复制、不导入。副本包括历史 Message、向量、binding、owner record 与附件元数据；已发布附件通过原 Artifact 读取 owner 校验后复制其字节。验证 Message、binding、owner record 和 Artifact 只写入此目录；正式消息库及插件数据不因此变化。Python 环境仍只读已发布的不可变环境及原路径。

验证程序可增加其消息和领域结果、按各 owner 原有协议修改副本；没有自动减少或 GC。退出只关闭 Task、进程、MCP、Root、模块与数据连接，不删除证据目录。清理失败由现存 ValidationHost 保留真实资源和候选租约，原 owner 重试成功后才释放；程序仍在执行或资源未清理时不得发布候选。验证代码、数据副本及 journal 中的组件身份和路径提供恢复证据，进程死亡后不自动重跑验证。

普通 `plugin_update` 来源在自己的 `owner_records` 中只增原验证请求、Session 和固定发送者引用；记录不原位推进执行阶段，更新阶段只读取 Core journal。原请求不自动减少，也不会在进程恢复时触发重装或重新验证。报告正文由正式 Message 独占，与 Delivery 的首次选路同事务提交；重启读取原正文和发送回执。活动验证和本次已尝试集合只在来源内存中，关闭时释放，不伪装成持久队列。

### 第 09 层候选的临时忙闲状态

Delivery provider 的 Core Tasks 按目标 key 持有活动计数和短发送排他权，跨正式/归档 Root 共用。Reply 的待输入活动、实际程序活动、Delivery 的发送活动与启动恢复占位都不持久化，不新增 Run、busy 表或 probe epoch；进程重启分别从现有 Input/Control 与 owner 自己的 passive pending 恢复。未知发送记录继续保留，但一次实际查询结束后释放本次活动。正式发布使用 closed target lease，在开放接纳前同步准备这些临时状态；失败与停止归还活动后再关闭 Tasks，不把内存释放解释成消息、工具或发送事实已经回滚。

新链路的 `PROCESSES` 保留现有 Local / Host Bridge 的实际进程表与清理证据；只新增宿主级准入/排空屏障，无新的持久状态表。工具 key、调用回执与作业状态仍归各普通插件。正常 spawn 增加短命进程，stdio 消费增量输出，明确 stop/owner cleanup 或宿主关闭按现有物理进程协议减少；失败保留原 manager/失败进程身份，不能先清空资源指针。此能力不改变消息、附件、归档或历史诊断数据的减少合同。


标准工具 File 读取的图片先按既有后端规则规范化，再由 Artifact owner 原子导入；其 Message 只增加附件引用，不反写原文件。Shell 当前程序结束只减少所属 `(plugin owner, session_id/source 或显式 job key)` 的短命进程；ToolCall、ToolResult、归档与 binding 保留。清理先校验实际调用的原 Tool binding，再在同一 current scope 直接使用 `SHELL_OWNERS`，不为一次清理写入临时 binding，也没有删除或业务终态写权。清理失败保留物理进程表及诊断，不改完成的 Output；Host Bridge 的未确认清理隔离只活在当前 client manager 内，重启不持久化，实际宿主 boot 清理仍由 Bridge/Guardian 确认。

### 明确 abandon 的工具结算（RUN-008）

| 对象 | 正常增加及 owner | 原位更新 / 逻辑失效 | 物理减少与恢复证据 |
|---|---|---|---|
| `sessions.db/messages` 的 Control/ToolResult | 来源追加 abandon；Tools 按原 call_ref 追加唯一 denied/interrupted，已有结果不变 | 不原位改写。Control 仅关闭指定来源前缀；迟到返回不得追加第二结果 | 当前无自动减少；Session DB 原生备份保留控制、调用、结果与关联顺序 |
| Tools 的 `owner_records` | 默认消息调用从 ToolCall 取得请求和默认结果身份，prepare 后增加 prepared；独立调用或自定义结果身份仍先增加 requested；启动追赶可为未执行的被放弃调用增加 done | requested → prepared → started → done；abandon 可将前三者推进 done。结果正文与指针同事务提交，done 不覆盖 | 不删除或批量改写旧回执；旧 prepared/started/done 仍可读，完整 DB 及 binding/归档是恢复证据 |
| Shell binding 与短命进程 | 新不可变 binding 增加按 abandon 分区的标记；实际调用从持久前缀固定进程 owner | 旧 binding 不改写；同段 PTY 续接不换 owner，放弃后新段不复用旧分区 | 清理只减少旧分区进程，不减少消息或归档。效果与清理 Task 保留 generation/重启许可到实际退出；失败保留原进程及诊断 |

本轮只在一次性 fixture 中验证，没有写正式 workspace。没有新增 SQL schema 或自动迁移；旧版程序不认识 requested/interrupted 时不能直接作为已运行新版数据的恢复方案。完整语义见 [0059](../decisions/0059-abandon-settles-tool-calls.md)。

### Subagent / Wake 内部 Message（SEC-011）

来源接纳独立内部工作时新增 Session、Input 和来源自己的恢复记录；回复程序只追加 Output、ToolResult，工具和 Delivery owner 原位推进各自回执。来源取消或失败只记录控制/业务终态，不删除消息。内部 Session 固定 `visibility=internal`、`learning=excluded`，默认投递策略排除它们。已有旧 Turn 记录保持原值，不回填猜测消息或自动重跑；正式迁移另走发布流程。当前没有自动减少条件。恢复证据包括同一 `sessions.db` 的完整消息、owner_records、binding 与业务插件数据备份；选择和 ACK 仍由 EventMail/Wake 原 owner 提交。见 [0057](../decisions/0057-internal-source-messages.md)。

以下两段记录旧凭据与数据复制实现；当前不再从正式环境复制业务数据，按上文 0071 执行。

原生 Sender 的凭据仍由原 plugin-data 的 `config.local.toml` 拥有。静态 `credential_paths` 授予通用短租约，旧 Channel 声明只授予自身 factory；二者的并集只用于脱敏。验证副本的数据排除只由 `validation.exclude_data_paths` 显式声明，不从凭据声明推断文件名。归档只增加原配置版本和 CredentialRef，不保存明文或复制新 token。用户改写/撤销配置后，旧 binding 版本检查失败；没有自动凭据迁移、轮换或减少。本任务只写隔离 fixture 配置，未操作正式凭据。

业务验证先从正式 MessageLog 读取一次 binding，读取历史 manifest 并与 current 组件的 `exclude_data_paths` 声明合并；这份并集在 current data 首次复制前生效。current data/workspace（含图）复制完成后，再只用 MessageLog 原生 backup 固定已提交消息并打开副本，复制期间追加的 Message 因而不会成为图的悬空引用。未被声明为排除路径的普通数据（包括普通配置）仍可复制，旧组件代码、历史独有数据和 workspace 不随 binding 复活。这样既保留消息图已有引用，又阻止新版本移除声明后通过共用目录读到旧 secret。验证副本保留原有恢复/不自动删除协议。

### 2026-09-07 · 首次 App、工作台读取与 embedding binding

`init_workspace` 不打开 `MessageLog`，也不创建或迁移 `sessions.db`；新库由后续 `build_core_runtime` 创建消息 schema。会加载本地 runtime 的启动命令先执行 `migrate_installation` 的原 yoyo 链，再由 `build_core_runtime` 打开已迁移的 `sessions.db` 并核对 schema；已有库不能由初始化覆盖，`init` 对既有库不做迁移或写入。`init --force` 在重置配置模板前写入 0600 的独立 `.before-init-*.bak` 并核对字节；已有 VEDA、Context 配置和 Meme manifest 一律保留。新 `20260907_01_context_material_grants` 只在目标文件不存在时增加普通 Context 授权，完整临时文件刷盘后无覆盖发布并 fsync 目录；已有文件没有原位更新、逻辑失效或物理减少。失败只清理本次临时文件，操作者原配置与任何运行库保持不变。

工作台移除 `sessions.db` 文件授权与注册时的 SessionStore。只读异步路由从 middleware 已持有的 exact snapshot 取得 MessageCatalog，按原目录 cursor 和固定消息上界读取；返回原始 Message 正文与当前 Session 属性，不转换成另一份持久消息。旧编辑、删除和 compaction 管理路由不再注册；它们不能从旧 interaction 管理协议取得新 Message 的写入/减少权。历史库、旧摘要账、学习出处、附件和出站回执均保持，未接管能力沿原 TODO 单独交付。

Akasha optional health 和内存中的启动锁、writer 指针不是持久事实。首次实际启用仍使用消费 owner 已有的切换上界；正常学习继续增加固定消息向量和原子发布图/消费出处，未配置模型或新默认空间不匹配不会重建、清空或混写图。已发布的历史空间内部不一致属于损坏，不能降级成无记忆。

Embedding 的保存引用复用不可变 `bindings` 与代码归档：Models 注册表从实际选中的 driver Context 固定 models+driver 闭包，只增加 `model_id/space_identity/dimensions` 元数据。Akasha 工具的普通 capture 固定该引用；无模型时保存明确不可用原因，后续新 binding 才重新选择。旧引用不更新、没有逻辑失效标记或自动 GC。打开时从指定归档服务检查当前同名模型 identity/维度，默认模型变化不会重定向调用；endpoint/auth identity/config/空间变化会在嵌入前失败。同一 connection+auth identity 的 token refresh 沿既有 Models credential handle 读取当前凭据，不把 secret 存入代码或 binding，也不引入第二套模型设置历史库。

上述变化只在一次性 workspace 验收。源码恢复点为 `/tmp/message-app-composition-backup-20260907`；新增 yoyo、前端 source 与新测试可单独回退，未迁移正式 workspace。新库初始化/完整 App/模型设置与学习/真实归档召回/只读工作台和原始消息 SQL dump 保全已有集成证据，后续累计 Gate 单独报告。


### 执行失败终态迁移（0063，历史迁移记录）

Yoyo `20260909_02_execution_failures` 当时由 workspace 独占锁保护，迁移旧客户端命令、Models 调用账、Wake attempt v8→v9 和旧 Core Delivery v1→v2。旧失败终态映射为 completed error/error/failed，其余行与字段完整保留，不减少 Message、附件或任何数据库行。当前不新增旧客户端回执，未完成 handoff 不裁切；恢复证据为各 `backups/*-errors/<id>/` 的原库、manifest 与迁移前后字段及 integrity 检查。

旧 Message ToolResult/owner 回执只在读取边界解释，原正文不改写。Wake 失败关闭原 Pointer、实际引用 Content 成员和 Drift revision；Alert 结束原领取但不声明送达。scheduler fire 与子任务通知也以原发送回执关闭等待，不再次发送失败效果。具体运行策略见 [0063](../decisions/0063-execution-failures-have-terminal-results.md)。


## 分发来源组合（0082）

`PluginSelection` 仍独占完整运行输入；停止期准备后只提交一次完整 Root。v4 descriptor 可增加不可变的 `distribution_source` commit，读取时核对归档 provenance；旧 descriptor、Root 和源码不改写。首次 distribution receipt 永久保留作为旧 cache 来源证明，启动标记不再是版本选择。内置升级只增加归档与固定 Python 环境；退役只减少当前 selection 成员，旧 cache、环境、plugin-data、配置、Message 和 Session 均不自动减少。manifest 只为新默认项增加选择，保留既有布尔值；内置停用及外置同 ID 覆盖的卸载保留 false。选择版本即接受 Core/内置 Yoyo：停止期持锁推进成功账本，迁移后才提交组合。内置配置允许由迁移更新并归档，失败重试保留已迁移输入；外置配置与数据仍由自身负责。迁移步骤只按已声明合同增加或更新状态，不授予删除权。准备/CAS/运行成功分别报告，已执行的数据写入不因旧 selection 保留而自动回滚。详见 [0082](../decisions/0082-distribution-owned-plugin-composition.md)。
