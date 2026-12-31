# Core migrations

Core 迁移只处理 Core 自己拥有的中立状态；业务迁移仍由插件自己的 bundle 提供。
是否待执行由目标 workspace 的 Yoyo 成功回执决定，不由源码目录决定。

例如，`20260921_01_plugin_update_input_ref.py` 只为已有
`runtime/plugin-reloads.sqlite3` 的 `plugin_updates` 增加 nullable `input_ref`，
先建立命名 SQLite 恢复点并保留全部旧行；新 workspace 没有该数据库时走明确的
fresh-install no-op，由 `ReloadJournal` 创建当前 schema。判断实际升级结果还需核对
目标表结构与旧行保留，源文件存在本身不是已升级证据。

迁移回调接收 Yoyo 提供的 connection，但目标数据库由 migration context 确定；升级前
创建唯一的 `plugin-reloads.sqlite3.before-input-ref.<uuid>.bak`，在单一事务中只执行
`ALTER TABLE ... ADD COLUMN input_ref TEXT`，随后核对已知 ALTER 后 schema 和
`integrity_check`；测试源另核对旧行、外键与索引。已经是新 schema 时不重复备份或写入；旧 schema、缺表和未知形状
均 fail-loud。没有 downgrade：恢复必须由维护者选择命名备份并另行核对，普通启动也
不会偷偷迁移或重写整库。

`20270101_01_plugin_update_decisions.py` 在合同重启表之后增加按原安装 ID
关联的 `plugin_package_checks` 与 `plugin_update_observations`，以及已提交输入的
部分索引 `plugin_update_input`。已有 journal
先作 SQLite 原生备份 `plugin-reloads.sqlite3.before-update-decisions.<uuid>.bak`。
只接受这三项都不存在或都满足当前定义的库，不回填历史检查结果。
发布预检在迁移前核对已装指针时，允许从完整前代库的只读副本核对最后一次已提交安装。
未提交的安装不能证明归属；普通启动、回执与恢复仍要求完整新结构。迁移检查旧表、
备份与升级后的完整性，已有业务行不变。恢复时在维护锁内同时核对并恢复匹配的
Yoyo 回执、安装指针、工作区选择与 journal，避免拿旧库覆盖迁移之后的新请求。

正式迁移的写入范围、备份和验收由每个迁移声明负责。历史脚本见
[Decision-0066](../../docs/decisions/0066-yoyo-current-baseline.md) 的恢复点。
