import { useMemo, useRef, useState } from "react";
import { Minimize2 } from "lucide-react";
import { render, SeparatorDisclosure, type PluginUiDefinition } from "@akashic/chat-ui-v1";
import "./plugin-ui.css";

// 与 plugin.py 的 _display_boundary 公开的字段一一对应。
interface CompactionBoundary {
  trigger: "idle" | "soft_limit" | "context_overflow";
  mode?: "background" | "in_turn";
  generation: number;
  tokensBefore: number;
  tokensAfter: number;
  summaryPreview: string;
}

interface CompactionAnchor {
  id: string;
  label: string;
  lineIndex: number;
}

const TRIGGER_LABELS: Record<CompactionBoundary["trigger"], string> = {
  idle: "空闲自动压缩",
  soft_limit: "容量软水位",
  context_overflow: "容量触顶",
};

// 只认本插件公开的边界形状；不认识的值交回宿主的“无法展示”。
function readBoundary(value: unknown): CompactionBoundary | null {
  if (value === null || typeof value !== "object" || Array.isArray(value)) return null;
  const item = value as Record<string, unknown>;
  const integer = (field: unknown): field is number => Number.isInteger(field) && (field as number) >= 0;
  if (typeof item.reference !== "string" || !item.reference || !(String(item.trigger) in TRIGGER_LABELS)
    || !(item.mode === undefined || item.mode === "background" || item.mode === "in_turn")
    || !integer(item.generation) || !integer(item.tokens_before) || !integer(item.tokens_after)
    || !(item.summary_preview === undefined || typeof item.summary_preview === "string")) return null;
  return {
    trigger: item.trigger as CompactionBoundary["trigger"],
    mode: item.mode,
    generation: item.generation,
    tokensBefore: item.tokens_before,
    tokensAfter: item.tokens_after,
    summaryPreview: item.summary_preview ?? "",
  };
}

function formatCompactTokenCount(tokens: number): string {
  if (tokens >= 10_000) return `${Math.round(tokens / 1000)}k`;
  if (tokens >= 1_000) return `${(tokens / 1000).toFixed(1).replace(/\.0$/u, "")}k`;
  return String(tokens);
}

// 摘要里值得回看的锚点：代码名、路径、带单位的数字，最多 6 个。
function extractCompactionAnchors(lines: readonly string[]): CompactionAnchor[] {
  const anchors: CompactionAnchor[] = [];
  const seen = new Set<string>();
  const add = (raw: string, lineIndex: number) => {
    if (anchors.length >= 6) return;
    const label = raw.trim().replace(/^`|`$/g, "");
    if (!label || label.length < 3 || label.length > 36 || seen.has(label)) return;
    seen.add(label);
    anchors.push({ id: `${lineIndex}-${label}`, label, lineIndex });
  };
  for (let lineIndex = 0; lineIndex < lines.length && anchors.length < 6; lineIndex += 1) {
    const line = lines[lineIndex];
    const withoutUrls = line.replace(/https?:\/\/\S+/gu, " ");
    for (const match of line.matchAll(/`([^`\n]{3,36})`/gu)) add(match[1], lineIndex);
    for (const match of withoutUrls.matchAll(/(?:^|[\s(（【"'`])((?:\/[\w.-]+){2,})/gu)) add(match[1], lineIndex);
    for (const match of withoutUrls.matchAll(/(?:^|[^\w.])(\d+(?:\.\d+)?\s*(?:GiB|MiB|GB|MB|ms|s|px|tokens?|k|K|%))(?![\w.])/gu)) add(match[1], lineIndex);
    for (const match of withoutUrls.matchAll(/(\d+(?:\.\d+)?\s*(?:次|个|行))/gu)) add(match[1], lineIndex);
  }
  return anchors;
}

function boundaryLabel(boundary: CompactionBoundary): string {
  const saved = Math.max(0, boundary.tokensBefore - boundary.tokensAfter);
  const verb = boundary.mode === "background" ? "已后台自动压缩" : "已压缩会话";
  return saved > 0 ? `${verb} · 省下 ${formatCompactTokenCount(saved)} tokens`
    : boundary.tokensBefore > 0 ? `${verb} · 原 ${formatCompactTokenCount(boundary.tokensBefore)} tokens`
    : verb;
}

/** 压缩边界的细节：节省体积、摘要正文与边缘锚点；外框分隔条由宿主提供。 */
function CompactionDetail({ boundary }: { boundary: CompactionBoundary }) {
  const [activeAnchorId, setActiveAnchorId] = useState<string | null>(null);
  const previewRef = useRef<HTMLDivElement | null>(null);
  const lineRefs = useRef<(HTMLParagraphElement | null)[]>([]);
  const saved = Math.max(0, boundary.tokensBefore - boundary.tokensAfter);
  const ratio = boundary.tokensBefore > 0 ? Math.round((saved / boundary.tokensBefore) * 100) : 0;
  const triggerLabel = boundary.mode === "background" ? "后台空闲自动压缩" : TRIGGER_LABELS[boundary.trigger];
  const lines = useMemo(
    () => boundary.summaryPreview.split(/\r?\n/u).map((line) => line.trimEnd()).filter(Boolean),
    [boundary.summaryPreview],
  );
  const anchors = useMemo(() => extractCompactionAnchors(lines), [lines]);
  const activeLine = anchors.find((anchor) => anchor.id === activeAnchorId)?.lineIndex ?? null;
  // 点锚点高亮所在行并滚到预览中间；再点一次取消。
  const jumpToAnchor = (anchor: CompactionAnchor) => {
    setActiveAnchorId((current) => (current === anchor.id ? null : anchor.id));
    const preview = previewRef.current;
    const lineEl = lineRefs.current[anchor.lineIndex];
    if (activeAnchorId === anchor.id || !preview || !lineEl) return;
    const targetTop = Math.max(0, lineEl.offsetTop - preview.offsetTop - Math.max(0, (preview.clientHeight - lineEl.offsetHeight) / 2));
    preview.scrollTo({ top: targetTop, behavior: "smooth" });
  };
  return <div className="compaction-boundary">
    <div className="compaction-boundary__meta-row">
      <p className="compaction-boundary__meta">
        {triggerLabel} · {boundary.tokensBefore.toLocaleString()} → {boundary.tokensAfter.toLocaleString()} tokens · 第 {boundary.generation} 代摘要
      </p>
      {ratio > 0 ? <span className="compaction-boundary__ratio">−{ratio}%</span> : null}
    </div>
    {lines.length ? <div className={`compaction-boundary__grid${anchors.length ? " has-anchors" : ""}`}>
      <div ref={previewRef} className="compaction-boundary__preview">
        {lines.map((line, index) => <p key={index} ref={(node) => { lineRefs.current[index] = node; }}
          className={`compaction-boundary__line${activeLine === index ? " is-highlighted" : ""}`}>{line}</p>)}
      </div>
      {anchors.length ? <aside className="compaction-boundary__anchors" aria-label="摘要保留的关键锚点">
        <span className="compaction-boundary__anchors-title">保留锚点 · {anchors.length}</span>
        <div className="compaction-boundary__anchors-list">
          {anchors.map((anchor) => <button key={anchor.id} type="button"
            className={`compaction-boundary__anchor${activeAnchorId === anchor.id ? " is-active" : ""}`}
            aria-pressed={activeAnchorId === anchor.id} onClick={() => jumpToAnchor(anchor)}>
            <span className="compaction-boundary__anchor-dot" aria-hidden="true" />
            <span>{anchor.label}</span>
          </button>)}
        </div>
      </aside> : null}
    </div> : null}
  </div>;
}

const definition: PluginUiDefinition = {
  slots: {
    // 压缩边界部件：默认收起成一行分隔条，点开看节省体积、摘要正文与锚点。
    "message.part": {
      accepts: (block) => block.kind === "compaction.boundary" && readBoundary(block.value) !== null,
      mount(host, context) {
        const boundary = readBoundary(context.block.value);
        return boundary ? render(host, <SeparatorDisclosure icon={<Minimize2 size={12} aria-hidden="true" />}
          label={boundaryLabel(boundary)} standalone={context.block.standalone}>
          <CompactionDetail boundary={boundary} />
        </SeparatorDisclosure>) : undefined;
      },
    },
  },
};
export default definition;
