import { cn } from "@/lib/utils";
import type { ReactNode } from "react";

type ChipTone = "default" | "ok" | "accent" | "warn" | "err" | "muted";

export function Chip({
  children,
  tone = "default",
  className,
  as: As = "span",
  ...rest
}: {
  children: ReactNode;
  tone?: ChipTone;
  className?: string;
  as?: React.ElementType;
} & React.HTMLAttributes<HTMLElement>) {
  return (
    <As className={cn("chip", tone !== "default" && tone, className)} {...rest}>
      {children}
    </As>
  );
}
