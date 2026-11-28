#!/bin/sh
set -eu

origin="${AKASHIC_INSTALL_ORIGIN:-https://github.com/kachofugetsu09/akashic-agent.git}"
requested_commit=""
# 函数内 shift 不改变调用者参数；路径按原始 argv 转发，不用字符串拆词。
parse_args() {
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --commit)
                [ "$#" -ge 2 ] || { echo "--commit requires a value" >&2; exit 2; }
                requested_commit="$2"
                shift 2
                ;;
            --plan|--inputs|--mise)
                [ "$#" -ge 2 ] || { echo "$1 requires a value" >&2; exit 2; }
                shift 2
                ;;
            --extra-repo|--extra-inputs)
                [ "$#" -ge 2 ] || { echo "$1 requires a value" >&2; exit 2; }
                shift 2
                ;;
            --yes|--no-activate|--backup|--no-extra|--allow-retire) shift ;;
            *) echo "unsupported bootstrap argument: $1" >&2; exit 2 ;;
        esac
    done
}
parse_args "$@"

command -v git >/dev/null 2>&1 || { echo "git is required" >&2; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "python3 is required" >&2; exit 1; }

if [ -z "$requested_commit" ]; then
    requested_commit="$(git ls-remote --exit-code "$origin" refs/heads/main | awk 'NR == 1 {print $1}')"
    set -- "$@" --commit "$requested_commit"
fi
case "$requested_commit" in
    *[!0-9a-f]*|'') echo "target commit must be a lowercase SHA" >&2; exit 2 ;;
esac
[ "${#requested_commit}" -eq 40 ] || { echo "target commit must be 40 characters" >&2; exit 2; }

temporary="$(mktemp -d -t akashic-install.XXXXXX)"
trap 'rm -rf "$temporary"' EXIT HUP INT TERM
git -C "$temporary" init -q
git -C "$temporary" remote add origin "$origin"
git -C "$temporary" fetch --quiet --depth=1 origin "$requested_commit"
git -C "$temporary" checkout --quiet --detach FETCH_HEAD

# 默认发行根在 /srv/data 下；普通用户第一次装时用 sudo 建好并交给自己，之后的安装与自部署都不再需要 root 写它。
root="${AKASHIC_RELEASE_ROOT:-/srv/data/services/akashic}"
if [ ! -d "$root" ]; then
    sudo install -d -o "$(id -un)" -g "$(id -gn)" -m 0755 "$root"
fi

# curl | sh 时标准输入是脚本本身；确认与选包的提问改从终端读。
# 节点可读不代表有控制终端（无 PTY 的 ssh、cron）；真能打开才改从终端读，否则保留 --yes 的非交互入口。
if [ ! -t 0 ] && (: < /dev/tty) 2>/dev/null; then
    python3 "$temporary/scripts/akashic_release/cli.py" install \
        --source-checkout "$temporary" --origin "$origin" --root "$root" "$@" < /dev/tty
    exit $?
fi
python3 "$temporary/scripts/akashic_release/cli.py" install \
    --source-checkout "$temporary" --origin "$origin" --root "$root" "$@"
