import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "cn";
import { Slot } from "radix-ui";

const badgeVariants = cva(
  "inline-flex min-h-7 w-fit items-center gap-1.5 rounded-control border px-3 py-0.5 text-sm font-medium",
  {
    variants: {
      variant: {
        neutral: "border-line bg-surface text-ink",
        proof: "border-transparent bg-proof-tint text-ink",
        caution: "border-transparent bg-caution-tint text-caution",
        danger: "border-transparent bg-danger-tint text-danger",
      },
    },
    defaultVariants: {
      variant: "neutral",
    },
  },
);

function Badge({
  className,
  variant = "neutral",
  asChild = false,
  ...props
}: React.ComponentProps<"span"> & VariantProps<typeof badgeVariants> & { asChild?: boolean }) {
  const Comp = asChild ? Slot.Root : "span";

  return (
    <Comp
      data-slot="badge"
      data-variant={variant}
      className={cn(badgeVariants({ variant }), className)}
      {...props}
    />
  );
}

export { Badge, badgeVariants };
