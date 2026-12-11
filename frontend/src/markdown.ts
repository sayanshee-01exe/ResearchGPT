// Rendering rules for model-written Markdown (OWASP LLM05: treat model output
// as untrusted). Raw HTML is skipped, links may only use http, https or
// mailto, and images are never loaded. [Source: Title] citations become chips.

/** The minimal mdast shape this file touches. */
interface MdNode {
  type: string;
  value?: string;
  children?: MdNode[];
  data?: Record<string, unknown>;
}

// Same form the backend's output checker parses (guardrails/output.py).
const CITATION_RE = /\[Source:\s*([^\]\n]+?)\s*\]/g;
const UNVERIFIED = " (unverified)";

/** Only http, https and mailto URLs survive; anything else becomes "". */
export function safeUrl(url: string): string {
  return /^(?:https?:|mailto:)/i.test(url.trim()) ? url : "";
}

function citation(title: string): MdNode {
  const unverified = title.endsWith(UNVERIFIED);
  const shown = unverified ? title.slice(0, -UNVERIFIED.length) : title;
  return {
    type: "citation",
    // mdast-util-to-hast turns an unknown node with hName into that element.
    data: {
      hName: "cite",
      hProperties: {
        className: unverified ? ["source-chip", "source-chip-unverified"] : ["source-chip"],
        title: unverified
          ? `Unverified source: ${shown} (no retrieved document has this title)`
          : `Source: ${shown}`,
      },
    },
    children: [{ type: "text", value: shown }],
  };
}

/** Text with each [Source: Title] split out as a citation node. */
export function splitCitations(text: string): MdNode[] {
  const out: MdNode[] = [];
  let last = 0;
  for (const match of text.matchAll(CITATION_RE)) {
    const start = match.index ?? 0;
    if (start > last) out.push({ type: "text", value: text.slice(last, start) });
    out.push(citation(match[1]));
    last = start + match[0].length;
  }
  if (last < text.length) out.push({ type: "text", value: text.slice(last) });
  return out;
}

function visit(node: MdNode): void {
  if (!node.children) return;
  node.children = node.children.flatMap((child) => {
    if (child.type === "text" && child.value) return splitCitations(child.value);
    visit(child);
    return [child];
  });
}

/** Remark plugin: render [Source: Title] as a <cite class="source-chip">. */
export function remarkCitations() {
  return (tree: MdNode) => visit(tree);
}
