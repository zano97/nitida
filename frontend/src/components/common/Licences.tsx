import { useQuery } from "@tanstack/react-query";

import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog";

/** What Nitida is made of. The text is written by scripts/licences.py. */
export function Licences() {
  return (
    <Dialog>
      <DialogTrigger asChild>
        <Button size="sm" variant="ghost">Licences of the components</Button>
      </DialogTrigger>
      <DialogContent className="max-w-4xl" aria-describedby={undefined}>
        <DialogHeader>
          <DialogTitle>Licences of the components</DialogTitle>
        </DialogHeader>
        <Text />
      </DialogContent>
    </Dialog>
  );
}

function Text() {
  const { data, isError } = useQuery({
    queryKey: ["system", "licences"],
    queryFn: () => fetch("/licences.txt").then((answer) => answer.text()),
    staleTime: Infinity,
  });
  return (
    <pre tabIndex={0} className="mt-3 max-h-[70vh] overflow-auto whitespace-pre-wrap rounded-md border p-3 font-mono text-xs leading-relaxed outline-none focus-visible:border-[var(--accent)]">
      {data ?? (isError ? "The text cannot be read." : "…")}
    </pre>
  );
}
