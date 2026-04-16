import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
} from "@/components/ui/dialog";

interface ImageViewerDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  imageSrc: string;
  label: string;
}

export function ImageViewerDialog({
  open,
  onOpenChange,
  imageSrc,
  label,
}: ImageViewerDialogProps) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-[85vw] w-fit max-h-[90vh] p-0 gap-0 overflow-hidden">
        <DialogHeader className="px-6 py-3 border-b shrink-0">
          <DialogTitle className="text-sm font-medium">{label}</DialogTitle>
          <DialogDescription className="sr-only">Analysis image</DialogDescription>
        </DialogHeader>
        <div className="flex items-center justify-center p-4 overflow-auto bg-muted/10">
          <img
            src={imageSrc}
            alt={label}
            className="max-w-full max-h-[75vh] object-contain rounded"
          />
        </div>
      </DialogContent>
    </Dialog>
  );
}
