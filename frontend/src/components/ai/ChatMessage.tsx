import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import "katex/dist/katex.min.css";
import {
  User,
  Bot,
  Search,
  FileText,
  Activity,
  BarChart3,
  Image,
  Map,
  ChevronDown,
  ChevronRight,
  Loader2,
  ZoomIn,
  Database,
  Layers,
  Boxes,
  PieChart,
  AlertCircle,
} from "lucide-react";
import { Logo } from "@/components/brand/Logo";

export interface ProgressStep {
  stage: string;
  status: "trying" | "ok" | "fail";
  detail?: string;
  index?: number;
  total?: number;
}

export interface ToolEvent {
  type: "tool_start" | "tool_result";
  tool: string;
  args?: Record<string, unknown>;
  summary?: string;
  failed?: boolean;
  progress?: ProgressStep[];
}

export interface SourceInfo {
  title: string;
  authors: string;
  year: string;
  doi?: string;
  url?: string;
  index: number;
  /** True if a PDF was successfully downloaded for this source. */
  has_pdf?: boolean;
}

export interface ChatImage {
  src: string;
  label: string;
  tool?: string;
}

export interface ChatMsg {
  id: string;
  role: "user" | "assistant" | "tool_activity";
  content: string;
  toolEvents?: ToolEvent[];
  sources?: SourceInfo[];
  images?: ChatImage[];
  isStreaming?: boolean;
}

interface ChatMessageProps {
  message: ChatMsg;
  onViewPDF?: (sourceIndex: number) => void;
  onViewImage?: (image: ChatImage) => void;
}

const TOOL_ICONS: Record<string, React.ReactNode> = {
  search_literature: <Search className="h-3.5 w-3.5" />,
  read_paper: <FileText className="h-3.5 w-3.5" />,
  get_current_peaks: <Activity className="h-3.5 w-3.5" />,
  get_analysis_summary: <BarChart3 className="h-3.5 w-3.5" />,
  get_spectrum_image: <Image className="h-3.5 w-3.5" />,
  get_heatmap_image: <Map className="h-3.5 w-3.5" />,
  propose_heatmap_parameters: <Map className="h-3.5 w-3.5" />,
  list_mva_models: <Database className="h-3.5 w-3.5" />,
  get_mva_summary: <PieChart className="h-3.5 w-3.5" />,
  propose_mva_figures: <Layers className="h-3.5 w-3.5" />,
  get_mva_figure_image: <Boxes className="h-3.5 w-3.5" />,
  get_feature_matrix_info: <Database className="h-3.5 w-3.5" />,
};

const TOOL_LABELS: Record<string, string> = {
  search_literature: "Searching literature",
  read_paper: "Reading paper",
  get_current_peaks: "Checking your peaks",
  get_analysis_summary: "Reviewing analysis",
  get_spectrum_image: "Generating spectrum plot",
  get_heatmap_image: "Generating heatmap",
  propose_heatmap_parameters: "Listing heatmap parameters",
  list_mva_models: "Checking multivariate models",
  get_mva_summary: "Reading MVA result",
  propose_mva_figures: "Listing MVA visualizations",
  get_mva_figure_image: "Rendering MVA figure",
  get_feature_matrix_info: "Inspecting feature matrix",
};

// Human-friendly labels for progress stages inside a tool call.
// We deliberately collapse all PDF-source names (Unpaywall / OpenAlex /
// arXiv / Sci-Hub / direct URL / disk cache) into a single "Downloading"
// label — the resolver still tries all 6 Sci-Hub mirrors plus OA sources
// internally, but the user doesn't need per-source chatter.
const STAGE_LABELS: Record<string, string> = {
  search: "Searching",
  download: "Downloading paper",
  // The following may still arrive if other call sites (e.g. direct
  // paper-pdf endpoint) pass them through — keep them readable but
  // generic, not source-specific.
  cache: "Downloading paper",
  unpaywall: "Downloading paper",
  openalex: "Downloading paper",
  arxiv: "Downloading paper",
  "sci-hub": "Downloading paper",
  direct: "Downloading paper",
  extract: "Extracting text",
  render: "Rendering",
};

function stageDisplay(stage: string): string {
  return STAGE_LABELS[stage] || stage;
}

export function ChatMessage({ message, onViewPDF, onViewImage }: ChatMessageProps) {
  if (message.role === "user") {
    return (
      <div className="flex justify-end gap-2">
        <div className="max-w-[80%] rounded-2xl rounded-tr-sm bg-primary px-4 py-2.5 text-sm text-primary-foreground">
          <p className="whitespace-pre-wrap">{message.content}</p>
        </div>
        <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-muted">
          <User className="h-3.5 w-3.5" />
        </div>
      </div>
    );
  }

  if (message.role === "tool_activity") {
    return <ToolActivity events={message.toolEvents || []} />;
  }

  // Assistant message
  return (
    <div className="flex gap-2">
      <div
        className="shrink-0 flex items-center justify-center"
        style={{
          width: 28,
          height: 28,
          borderRadius: "50%",
          background: "var(--bg-elev)",
          border: "1px solid var(--line)",
        }}
      >
        <Logo variant="d" size={16} withWordmark={false} />
      </div>
      <div className="max-w-[85%] space-y-2">
        {/* Text content with markdown + LaTeX */}
        {message.content && (
          <div className="rounded-2xl rounded-tl-sm bg-muted/50 px-4 py-2.5 text-sm">
            <div className="prose prose-sm dark:prose-invert max-w-none prose-p:my-1.5 prose-li:my-0.5 prose-headings:mb-1.5 prose-headings:mt-3 prose-pre:bg-muted prose-pre:text-xs prose-code:text-xs prose-table:text-xs prose-th:px-2 prose-th:py-1 prose-td:px-2 prose-td:py-1 prose-table:border-collapse prose-thead:border-b-2 prose-thead:border-border">
              <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex]}>
                {message.content}
              </ReactMarkdown>
            </div>
            {message.isStreaming && (
              <span className="inline-block h-4 w-1 animate-pulse bg-primary/60 ml-0.5 align-middle" />
            )}
          </div>
        )}

        {/* Images AFTER text — from tool calls */}
        {message.images && message.images.length > 0 && (
          <div className="flex flex-wrap gap-2">
            {message.images.map((img, i) => (
              <button
                key={i}
                onClick={() => onViewImage?.(img)}
                className="group relative overflow-hidden rounded-xl border bg-muted/20 hover:border-primary/50 transition-all cursor-pointer"
                title={`Click to enlarge: ${img.label}`}
              >
                <img
                  src={img.src}
                  alt={img.label}
                  className="h-44 w-auto max-w-[320px] object-contain"
                />
                <div className="absolute inset-0 flex items-center justify-center bg-black/0 group-hover:bg-black/20 transition-colors">
                  <ZoomIn className="h-6 w-6 text-white opacity-0 group-hover:opacity-100 transition-opacity drop-shadow-lg" />
                </div>
                <div className="absolute bottom-0 inset-x-0 bg-gradient-to-t from-black/60 to-transparent px-2 py-1.5">
                  <p className="text-[10px] font-medium text-white truncate">{img.label}</p>
                </div>
              </button>
            ))}
          </div>
        )}

        {/* Sources */}
        {message.sources && message.sources.length > 0 && (
          <SourcesList sources={message.sources} onViewPDF={onViewPDF} />
        )}
      </div>
    </div>
  );
}


function ToolActivity({ events }: { events: ToolEvent[] }) {
  const [expanded, setExpanded] = useState(true);
  const lastEvent = events[events.length - 1];
  const isRunning = lastEvent?.type === "tool_start";
  const anyFailed = events.some((e) => e.failed);

  // The most recent "running" tool_start, if any — used for the progress rows.
  let liveToolIdx = -1;
  for (let i = events.length - 1; i >= 0; i--) {
    if (events[i].type === "tool_start") {
      liveToolIdx = i;
      break;
    }
  }

  return (
    <div className="ml-9">
      <button
        onClick={() => setExpanded(!expanded)}
        className={`flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs hover:bg-muted/60 transition-colors w-full text-left ${
          anyFailed
            ? "border-red-300 bg-red-50 text-red-700 dark:border-red-900/50 dark:bg-red-950/30 dark:text-red-400"
            : "bg-muted/30 text-muted-foreground"
        }`}
      >
        {isRunning ? (
          <Loader2 className="h-3 w-3 animate-spin text-blue-500 shrink-0" />
        ) : anyFailed ? (
          <AlertCircle className="h-3 w-3 text-red-500 shrink-0" />
        ) : (
          (expanded ? <ChevronDown className="h-3 w-3 shrink-0" /> : <ChevronRight className="h-3 w-3 shrink-0" />)
        )}
        <span className="font-medium truncate">
          {isRunning
            ? TOOL_LABELS[lastEvent.tool] || lastEvent.tool
            : `${events.filter((e) => e.type === "tool_result").length} tool call${
                events.filter((e) => e.type === "tool_result").length === 1 ? "" : "s"
              } completed`}
        </span>
        {isRunning && lastEvent.args?.query ? (
          <span className="text-muted-foreground/70 truncate">
            &mdash; &quot;{String(lastEvent.args.query)}&quot;
          </span>
        ) : null}
      </button>

      {expanded && (
        <div className="mt-1 ml-2 space-y-1 border-l-2 border-muted pl-3">
          {events.map((ev, i) => (
            <div key={i} className="space-y-0.5">
              <div className="flex items-start gap-1.5 text-xs text-muted-foreground">
                <span className="mt-0.5 shrink-0">
                  {TOOL_ICONS[ev.tool] || <Activity className="h-3.5 w-3.5" />}
                </span>
                <span className="min-w-0 flex-1">
                  {ev.type === "tool_start" ? (
                    <>
                      {TOOL_LABELS[ev.tool] || ev.tool}
                      {ev.args?.query ? `: "${String(ev.args.query)}"` : ""}
                    </>
                  ) : (
                    <span className={ev.failed ? "text-red-600 dark:text-red-400" : "text-foreground/70"}>
                      {ev.summary}
                    </span>
                  )}
                </span>
              </div>
              {/* Progress sub-events for the in-flight tool */}
              {i === liveToolIdx && ev.progress && ev.progress.length > 0 && (
                <div className="ml-5 space-y-0.5">
                  {ev.progress.slice(-8).map((p, pi) => (
                    <ProgressRow key={pi} step={p} />
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function ProgressRow({ step }: { step: ProgressStep }) {
  const dotColor =
    step.status === "ok"
      ? "bg-emerald-500"
      : step.status === "fail"
      ? "bg-red-500"
      : "bg-amber-400 animate-pulse";
  const textColor =
    step.status === "fail"
      ? "text-red-600 dark:text-red-400"
      : "text-muted-foreground";
  return (
    <div className="flex items-center gap-1.5 text-[11px]">
      <span className={`inline-block h-1.5 w-1.5 rounded-full shrink-0 ${dotColor}`} />
      <span className={`${textColor} truncate`}>
        <span className="font-medium">{stageDisplay(step.stage)}</span>
        {step.total ? (
          <span className="text-muted-foreground/60"> {step.index}/{step.total}</span>
        ) : null}
        {step.detail ? (
          <span className="text-muted-foreground/70"> &mdash; {step.detail}</span>
        ) : null}
      </span>
    </div>
  );
}


function SourcesList({
  sources,
  onViewPDF,
}: {
  sources: SourceInfo[];
  onViewPDF?: (index: number) => void;
}) {
  const [expanded, setExpanded] = useState(true);

  return (
    <div className="ml-0">
      <button
        onClick={() => setExpanded(!expanded)}
        className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground hover:text-foreground transition-colors"
      >
        {expanded ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
        <FileText className="h-3 w-3" />
        Sources ({sources.length})
      </button>

      {expanded && (
        <div className="mt-1.5 space-y-1">
          {sources.map((src) => (
            <div
              key={src.index}
              className="flex items-start gap-2 rounded-lg border bg-card px-3 py-2 text-xs"
            >
              <FileText className="h-3.5 w-3.5 mt-0.5 shrink-0 text-muted-foreground" />
              <div className="min-w-0 flex-1">
                <p className="font-medium leading-tight truncate">{src.title}</p>
                {src.authors && (
                  <p className="text-muted-foreground truncate mt-0.5">
                    {src.authors} {src.year ? `(${src.year})` : ""}
                  </p>
                )}
              </div>
              {/* Always show the button when a DOI or URL exists — even if
                  the initial batch download didn't capture bytes, clicking
                  will retry on demand and the viewer dialog shows a
                  graceful error if it truly can't be fetched. */}
              {(src.doi || src.url) && onViewPDF && (
                <button
                  onClick={() => onViewPDF(src.index)}
                  className="shrink-0 rounded px-2 py-1 text-[10px] font-medium text-primary hover:bg-primary/10 transition-colors"
                >
                  View PDF
                </button>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
