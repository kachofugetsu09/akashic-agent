from __future__ import annotations
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

_PROJECT_ROOT = Path(__file__).parents[1]

def _applied_ids(ledger: Path) -> tuple[str, ...]:
    if not ledger.exists():
        return ()
    with closing(sqlite3.connect(ledger)) as connection:
        try:
            rows = connection.execute(
                "SELECT migration_id FROM _yoyo_migration ORDER BY rowid"
            ).fetchall()
        except sqlite3.OperationalError as error:
            if "no such table" not in str(error).lower():
                raise
            return ()
    return tuple(str(row[0]) for row in rows)

def test_core_only_cli_restarts_after_creating_runtime_data(
    tmp_path: Path,
) -> None:
    """CLI startup must not discover checkout plugins implicitly."""

    config = tmp_path / "config.toml"
    workspace = tmp_path / "workspace"
    environment = dict(os.environ)
    environment["AKASHIC_PLUGIN_HOME"] = str(tmp_path / "plugin-home")
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(_PROJECT_ROOT / "sdk/python/src"), str(_PROJECT_ROOT))
    )
    arguments = ["--config", str(config), "--workspace", str(workspace)]
    commands = (
        ["init", *arguments],
        ["--inspect-modules", *arguments],
        ["--inspect-modules", *arguments],
    )
    for command in commands:
        result = subprocess.run(
            [sys.executable, str(_PROJECT_ROOT / "main.py"), *command],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=40,
        )
        assert result.returncode == 0, result.stdout + result.stderr

    assert (workspace / "migrations.sqlite3").is_file()
    assert set(_applied_ids(workspace / "migrations.sqlite3")) == {
        "20260921_01_plugin_update_input_ref",
        "20260928_01_plugin_config_updates",
        "20261006_01_config_update_receipts",
        "20261011_01_plugin_contract_restart",
        "20261019_01_vision_split",
        "20261019_02_skills_split",
        "20261019_03_shell_split",
        "20261019_04_files_split",
        "20261019_05_working_directory_rename",
        "20261019_06_web_provider_split",
        "20261111_01_patch_follows_preset",
        "20270101_01_plugin_update_decisions",
    }
    assert not (workspace / "sessions.db").exists()


def test_core_dependency_moves_to_official_replacement(tmp_path: Path) -> None:
    """换来源时 Core 先行只执行依赖闭包；其它官方 step 留到发布检查后。"""
    from agent.migrations import MigrationRunner
    from agent.plugins.source_resolver import ResolvedPluginSource
    from bootstrap.workspace_lock import WorkspaceMaintenanceLock

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "old-data").touch()
    core = tmp_path / "migrations/core"
    core.mkdir(parents=True)
    (core / "host.py").write_text(
        'from yoyo import step\n__depends__ = {"moved"}\nsteps = [step("INSERT INTO moved VALUES (1)")]\n'
    )
    (core.parent / "catalog.toml").write_text(
        'schema_version = 2\n[[migrations]]\nid = "moved"\nbundle = "fixture"\n'
    )
    bundles = tmp_path / "distribution/bundles"
    bundles.mkdir(parents=True)
    (bundles / "base.toml").write_text("schema_version = 1\n[rows]\n")
    (bundles.parent / "distribution.json").write_text('{"marketplace":"release","plugins":[]}')
    package = tmp_path / "target/fixture_migrations"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package.parent / "migration.catalog.toml").write_text(
        'schema_version = 2\nbundle_id = "fixture"\nversion = "1.0.0"\n'
        'migration_root = "fixture_migrations"\npackage_name = "fixture_migrations"\n'
        + ''.join(f'[[migrations]]\nid = "{name}"\npath = "{name}.py"\ndepends = []\ntransactional = true\n'
                  for name in ("moved", "later"))
    )
    for name in ("moved", "later"):
        (package / f"{name}.py").write_text(f'from yoyo import step\nsteps = [step("CREATE TABLE {name}(n INT)")]\n')
    runner = MigrationRunner(
        repo_root=tmp_path, workspace=workspace, config_path=tmp_path / "config.toml",
        plugins_home=tmp_path / "home", bundle_directory=bundles, fixed_sources=(),
        replacement_sources=(ResolvedPluginSource(package.parent, "installed", "release", "fixture"),),
    )
    lock = WorkspaceMaintenanceLock(workspace)
    lock.acquire()
    try:
        assert runner.check() == ("host", "later", "moved")
        assert runner.run_under_maintenance(lock, core_only=True).migrations == ("moved", "host")
        assert runner.run_under_maintenance(lock).migrations == ("later",)
        assert not runner.check()
    finally:
        lock.release()
