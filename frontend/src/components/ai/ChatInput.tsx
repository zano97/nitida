import { useRef, useState, useCallback, useEffect } from "react";
import { Send, BarChart3, Map, Activity } from "lucide-react";
import { Button } from "@/components/ui/button";

interface ContextAttachments {
  spectrum: boolean;
  heatmap: boolean;
  peaks: boolean;
}

interface ChatInputProps {
  onSend: (message: string, attachments: ContextAttachments) => void;
  disabled?: boolean;
  isStreaming?: boolean;
  hasSpectrum?: boolean;
  hasHeatmap?: boolean;
  hasPeaks?: boolean;
}

export function ChatInput({
  onSend,
  disabled = false,
  isStreaming = false,
  hasSpectrum = false,
  hasHeatmap = false,
  hasPeaks = false,
}: ChatInputProps) {
  const [message, setMessage] = useState("");
  const [attachments, setAttachments] = useState<ContextAttachments>({
    spectrum: false,
    heatmap: false,
    peaks: false,
  });
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const hasAnyContext = hasSpectrum || hasHeatmap || hasPeaks;

  const handleSend = useCallback(() => {
    const trimmed = message.trim();
    if (!trimmed || disabled || isStreaming) return;
    onSend(trimmed, attachments);
    setMessage("");
    setAttachments({ spectrum: false, heatmap: false, peaks: false });
    // Reset textarea height
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }
  }, [message, disabled, isStreaming, onSend, attachments]);

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  // Auto-resize textarea
  useEffect(() => {
    const el = textareaRef.current;
    if (el) {
      el.style.height = "auto";
      el.style.height = Math.min(el.scrollHeight, 160) + "px";
    }
  }, [message]);

  const toggleAttachment = (key: keyof ContextAttachments) => {
    setAttachments((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  return (
    <div className="border-t bg-background">
      {/* Context chips */}
      {hasAnyContext && (
        <div className="flex items-center gap-1.5 px-4 pt-3 pb-1">
          <span className="text-[10px] uppercase tracking-wider text-muted-foreground font-medium mr-1">
            Attach:
          </span>
          {hasPeaks && (
            <ContextChip
              icon={<Activity className="h-3 w-3" />}
              label="Peaks"
              active={attachments.peaks}
              onClick={() => toggleAttachment("peaks")}
            />
          )}
          {hasSpectrum && (
            <ContextChip
              icon={<BarChart3 className="h-3 w-3" />}
              label="Spectrum"
              active={attachments.spectrum}
              onClick={() => toggleAttachment("spectrum")}
            />
          )}
          {hasHeatmap && (
            <ContextChip
              icon={<Map className="h-3 w-3" />}
              label="Heatmap"
              active={attachments.heatmap}
              onClick={() => toggleAttachment("heatmap")}
            />
          )}
        </div>
      )}

      {/* Input area */}
      <div className="flex items-end gap-2 p-3">
        <textarea
          ref={textareaRef}
          value={message}
          onChange={(e) => setMessage(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={
            disabled
              ? "Load the model to start chatting..."
              : "Ask about Raman peaks, materials, or your data..."
          }
          disabled={disabled || isStreaming}
          rows={1}
          className="flex-1 resize-none rounded-xl border bg-muted/30 px-4 py-2.5 text-sm placeholder:text-muted-foreground/60 focus:outline-none focus:ring-2 focus:ring-primary/30 focus:border-primary/50 disabled:opacity-50 disabled:cursor-not-allowed"
        />
        <Button
          size="icon"
          onClick={handleSend}
          disabled={!message.trim() || disabled || isStreaming}
          className="h-10 w-10 shrink-0 rounded-xl"
        >
          <Send className="h-4 w-4" />
        </Button>
      </div>
    </div>
  );
}


function ContextChip({
  icon,
  label,
  active,
  onClick,
}: {
  icon: React.ReactNode;
  label: string;
  active: boolean;
  onClick: () => void;
}) {
  return (
    <button
      onClick={onClick}
      className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-1 text-[11px] font-medium transition-all ${
        active
          ? "border-primary/50 bg-primary/10 text-primary"
          : "border-transparent bg-muted/50 text-muted-foreground hover:bg-muted"
      }`}
    >
      {icon}
      {label}
    </button>
  );
}
