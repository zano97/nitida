import * as React from "react";
import { Slot } from "@radix-ui/react-slot";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

/* Button — restylato per il design system Spectra.
   Le varianti precedenti (default/outline/secondary/ghost/destructive/link)
   sono conservate per compatibilità retroattiva con tutte le pagine esistenti. */
const buttonVariants = cva(
  "inline-flex items-center justify-center gap-2 whitespace-nowrap font-medium transition-all duration-150 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 disabled:pointer-events-none disabled:opacity-50 active:translate-y-px",
  {
    variants: {
      variant: {
        // New Spectra variants
        accent: "btn accent",
        primary: "btn primary",
        spectra: "btn",
        // Legacy variants (kept for backwards compatibility, restyled via tokens)
        default: "btn primary",
        secondary: "btn",
        outline: "btn",
        ghost: "btn ghost",
        destructive: "btn danger",
        link: "text-accent-ink underline-offset-4 hover:underline",
      },
      size: {
        default: "",
        sm: "btn-size-sm",
        lg: "btn-size-lg",
        xs: "",
        icon: "",
      },
    },
    defaultVariants: { variant: "default", size: "default" },
  },
);

export interface ButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement>,
    VariantProps<typeof buttonVariants> {
  asChild?: boolean;
}

/* Size-only classes map to the Spectra .btn size modifiers.
   We still accept `size` so existing call-sites don't need to change. */
const sizeClass: Record<string, string> = {
  default: "",
  sm: "sm",
  lg: "",          // "lg" keeps default height 34 — Spectra's base btn is already compact
  xs: "xs",
  icon: "icon",
};

const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant, size, asChild = false, ...props }, ref) => {
    const Comp = asChild ? Slot : "button";
    const extra = sizeClass[(size as string) ?? "default"] ?? "";
    return (
      <Comp
        className={cn(buttonVariants({ variant, className }), extra)}
        ref={ref}
        {...props}
      />
    );
  },
);
Button.displayName = "Button";

export { Button, buttonVariants };
