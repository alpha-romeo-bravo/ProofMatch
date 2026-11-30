import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "cn";
import { Slot } from "radix-ui";

const buttonVariants = cva(
  "inline-flex min-h-11 shrink-0 items-center justify-center gap-2 rounded-control border border-transparent px-5 text-base font-medium whitespace-nowrap select-none transition-[color,background-color,opacity,scale] duration-(--duration-fast) motion-safe:active:scale-(--press-scale) disabled:pointer-events-none disabled:opacity-60",
  {
    variants: {
      variant: {
        default: "bg-proof text-on-proof hover:bg-proof/90",
        outline: "border-control bg-surface text-ink hover:bg-proof-tint",
        ghost: "text-ink hover:bg-proof-tint",
      },
    },
    defaultVariants: {
      variant: "default",
    },
  },
);

function Button({
  className,
  variant = "default",
  asChild = false,
  ...props
}: React.ComponentProps<"button"> &
  VariantProps<typeof buttonVariants> & {
    asChild?: boolean;
  }) {
  const Comp = asChild ? Slot.Root : "button";

  return (
    <Comp
      data-slot="button"
      data-variant={variant}
      className={cn(buttonVariants({ variant }), className)}
      {...props}
    />
  );
}

export { Button, buttonVariants };
