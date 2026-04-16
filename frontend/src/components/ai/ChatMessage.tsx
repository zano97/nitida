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
} from "lucide-react";

export interface ToolEvent {
  type: "tool_start" | "tool_result";
  tool: string;
  args?: Record<string, unknown>;
  summary?: string;
}

export interface SourceInfo {
  title: string;
  authors: string;
  year: string;
  doi?: string;
  url?: string;
  index: number;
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
};

const TOOL_LABELS: Record<string, string> = {
  search_literature: "Searching literature",
  read_paper: "Reading paper",
  get_current_peaks: "Checking your peaks",
  get_analysis_summary: "Reviewing analysis",
  get_spectrum_image: "Generating spectrum plot",
  get_heatmap_image: "Generating heatmap",
};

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
      <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-primary/10">
        <Bot className="h-3.5 w-3.5 text-primary" />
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
  const [expanded, setExpanded] = useState(false);
  const lastEvent = events[events.length - 1];
  const isRunning = lastEvent?.type === "tool_start";

  return (
    <div className="ml-9">
      <button
        onClick={() => setExpanded(!expanded)}
        className="flex items-center gap-1.5 rounded-lg border bg-muted/30 px-3 py-1.5 text-xs text-muted-foreground hover:bg-muted/50 transition-colors w-full text-left"
      >
        {isRunning ? (
          <Loader2 className="h-3 w-3 animate-spin text-blue-500" />
        ) : (
          (expanded ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />)
        )}
        <span className="font-medium">
          {isRunning
            ? TOOL_LABELS[lastEvent.tool] || lastEvent.tool
            : `${events.filter((e) => e.type === "tool_result").length} tool calls completed`}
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
            <div key={i} className="flex items-start gap-1.5 text-xs text-muted-foreground">
              {TOOL_ICONS[ev.tool] || <Activity className="h-3.5 w-3.5 mt-0.5" />}
              <span>
                {ev.type === "tool_start" ? (
                  <>{TOOL_LABELS[ev.tool] || ev.tool}{ev.args?.query ? `: "${String(ev.args.query)}"` : ""}</>
                ) : (
                  <span className="text-foreground/70">{ev.summary}</span>
                )}
              </span>
            </div>
          ))}
        </div>
      )}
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
