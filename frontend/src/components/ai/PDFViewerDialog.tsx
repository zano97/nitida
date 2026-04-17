import { useEffect, useState } from "react";
import { Loader2, ExternalLink, X } from "lucide-react";
import {
  Dialog,
  DialogPortal,
  DialogOverlay,
  DialogTitle,
  DialogDescription,
  DialogClose,
} from "@/components/ui/dialog";
import * as DialogPrimitive from "@radix-ui/react-dialog";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { getPaperPDF } from "@/api/ai";

interface PDFViewerDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  sourceIndex: number;
  title: string;
  doi?: string;
  url?: string;
}

export function PDFViewerDialog({
  open,
  onOpenChange,
  sourceIndex,
  title,
  doi,
  url,
}: PDFViewerDialogProps) {
  const [pdfUrl, setPdfUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) {
      // Cleanup blob URL when dialog closes
      if (pdfUrl) {
        URL.revokeObjectURL(pdfUrl);
        setPdfUrl(null);
      }
      setError(null);
      return;
    }

    let cancelled = false;

    async function fetchPDF() {
      setLoading(true);
      setError(null);
      try {
        const blob = await getPaperPDF(sourceIndex);
        // Guard: sometimes the backend returns a PDF with the wrong
        // content-type, or the blob is too small to be a real PDF. In
        // either case, showing a blank iframe is worse than a clear
        // error the user can act on.
        if (blob.size < 1024) {
          throw new Error("PDF could not be retrieved");
        }
        const pdfBlob =
          blob.type === "application/pdf"
            ? blob
            : new Blob([blob], { type: "application/pdf" });
        if (!cancelled) {
          const objectUrl = URL.createObjectURL(pdfBlob);
          setPdfUrl(objectUrl);
        }
      } catch (e: any) {
        if (!cancelled) {
          // Keep the UI message generic — the user doesn't need to see
          // the internal resolver source list.
          setError("Could not download PDF for this paper");
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    fetchPDF();

    return () => {
      cancelled = true;
    };
  }, [open, sourceIndex]);

  const externalUrl = doi ? `https://doi.org/${doi}` : url;

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogPortal>
        <DialogOverlay />
        <DialogPrimitive.Content className="fixed left-[50%] top-[50%] z-50 translate-x-[-50%] translate-y-[-50%] max-w-[90vw] w-[90vw] h-[92vh] max-h-[92vh] p-0 gap-0 overflow-hidden flex flex-col border bg-background shadow-lg rounded-lg">
        <div className="flex items-center justify-between gap-3 px-4 py-2 border-b shrink-0 min-h-0">
          <div className="min-w-0 flex-1">
            <DialogTitle className="text-xs font-medium leading-tight truncate">
              {title}
            </DialogTitle>
            <DialogDescription className="sr-only">PDF viewer</DialogDescription>
            {doi && (
              <p className="text-[10px] text-muted-foreground truncate">DOI: {doi}</p>
            )}
          </div>
          <div className="flex items-center gap-2 shrink-0">
            {externalUrl && (
              <a href={externalUrl} target="_blank" rel="noreferrer">
                <Button size="sm" variant="outline" className="h-6 text-[10px] gap-1 px-2">
                  <ExternalLink className="h-3 w-3" />
                  Open external
                </Button>
              </a>
            )}
            <DialogClose className="rounded-sm opacity-70 hover:opacity-100 transition-opacity">
              <X className="h-4 w-4" />
              <span className="sr-only">Close</span>
            </DialogClose>
          </div>
        </div>

        <div className="flex-1 min-h-0">
          {loading && (
            <div className="flex flex-col items-center justify-center h-full gap-3">
              <Loader2 className="h-8 w-8 animate-spin text-muted-foreground" />
              <p className="text-sm text-muted-foreground">Downloading paper...</p>
            </div>
          )}

          {error && (
            <div className="flex flex-col items-center justify-center h-full gap-3 px-8 text-center">
              <p className="text-sm text-muted-foreground">{error}</p>
              {externalUrl && (
                <a href={externalUrl} target="_blank" rel="noreferrer">
                  <Button size="sm" variant="outline" className="gap-1">
                    <ExternalLink className="h-3.5 w-3.5" />
                    Try opening externally
                  </Button>
                </a>
              )}
            </div>
          )}

          {pdfUrl && !loading && !error && (
            <iframe
              src={pdfUrl}
              title={title}
              className="w-full h-full border-0"
            />
          )}
        </div>
      </DialogPrimitive.Content>
      </DialogPortal>
    </Dialog>
  );
}
