import { useEffect, useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { KeyRound, Sparkles, Search, BookOpen, Copy, CheckCircle2, AlertTriangle } from "lucide-react";

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { Section } from "@/components/common/Section";
import { EmptyState } from "@/components/common/EmptyState";

import { saveAIKeys, getKeysStatus, startLiteratureSearch, getAIStatus, getAIResults, clearAIResults } from "@/api/ai";
import { useAppStore } from "@/store/appStore";
import type { PeakInfo } from "@/types/api";
import { toast } from "sonner";

export function AIPage() {
  const qc = useQueryClient();
  const materialName = useAppStore((s) => s.materialName);
  const setMaterialName = useAppStore((s) => s.setMaterialName);
  const setLiteraturePeaks = useAppStore((s) => s.setLiteraturePeaks);

  const [claudeKey, setClaudeKey] = useState("");
  const [braveKey, setBraveKey] = useState("");
  const [jobId, setJobId] = useState<string | null>(null);

  const { data: keysStatus } = useQuery({ queryKey: ["ai", "keys-status"], queryFn: getKeysStatus });

  const saveKeysMut = useMutation({
    mutationFn: () => saveAIKeys({ claude_api_key: claudeKey, brave_api_key: braveKey }),
    onSuccess: () => {
      setClaudeKey("");
      setBraveKey("");
      qc.invalidateQueries({ queryKey: ["ai", "keys-status"] });
    },
  });

  const searchMut = useMutation({
    mutationFn: () =>
      startLiteratureSearch({ material_name: materialName }),
    onSuccess: (r) => {
      setJobId(r.job_id);
    },
  });

  const { data: statusData } = useQuery({
    queryKey: ["ai", "status", jobId],
    queryFn: () => getAIStatus(jobId!),
    enabled: !!jobId,
    refetchInterval: (q) => {
      const d = q.state.data as any;
      if (!d) return 2000;
      return d.status === "running" ? 2000 : false;
    },
  });

  const { data: results } = useQuery({
    queryKey: ["ai", "results"],
    queryFn: getAIResults,
    enabled: statusData?.status === "completed",
  });

  useEffect(() => {
    if (statusData?.status === "completed") {
    }
  }, [statusData?.status]);

  const clearMut = useMutation({
    mutationFn: () => clearAIResults(),
    onSuccess: () => {
      setJobId(null);
      qc.invalidateQueries({ queryKey: ["ai"] });
    },
  });

  const usePeaksForFit = () => {
    if (results?.peaks?.length) {
      setLiteraturePeaks(results.peaks);
    }
  };

  return (
    <div className="space-y-6">
      <Section
        title="AI literature search"
        description="Use Claude + Google Scholar / Brave Search / Sci-Hub to extract known Raman peaks from the scientific literature for a given material."
      >
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <KeyRound className="h-4 w-4" /> API keys
            </CardTitle>
            <CardDescription>
              Needed to run literature searches. Keys are only stored in this browser session
              (backend memory) and never returned from the server.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            {keysStatus && !keysStatus.ai_available && (
              <div className="flex items-start gap-2 rounded-md bg-amber-500/10 px-3 py-2 text-xs text-amber-700 dark:text-amber-300">
                <AlertTriangle className="mt-0.5 h-4 w-4 flex-shrink-0" />
                <span>
                  AI libraries are not fully installed on the backend (anthropic, scholarly, PyPDF2, beautifulsoup4).
                </span>
              </div>
            )}
            <div className="grid gap-3 md:grid-cols-2">
              <div>
                <Label className="text-xs">Claude API key</Label>
                <Input
                  type="password"
                  value={claudeKey}
                  onChange={(e) => setClaudeKey(e.target.value)}
                  placeholder="sk-ant-…"
                />
                {keysStatus?.claude_set && <p className="mt-1 text-xs text-green-600">✓ Saved</p>}
              </div>
              <div>
                <Label className="text-xs">Brave Search API key (optional)</Label>
                <Input
                  type="password"
                  value={braveKey}
                  onChange={(e) => setBraveKey(e.target.value)}
                  placeholder="BS…"
                />
                {keysStatus?.brave_set && <p className="mt-1 text-xs text-green-600">✓ Saved</p>}
              </div>
            </div>
            <Button
              onClick={() => saveKeysMut.mutate()}
              disabled={!claudeKey || saveKeysMut.isPending}
            >
              Save keys
            </Button>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <Search className="h-4 w-4" /> Search
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <div>
              <Label className="text-xs">Material name</Label>
              <Input
                value={materialName}
                onChange={(e) => setMaterialName(e.target.value)}
                placeholder="e.g. Graphene, MoS2, Silicon"
              />
            </div>
            <Button
              onClick={() => searchMut.mutate()}
              disabled={!materialName || !keysStatus?.claude_set || searchMut.isPending || statusData?.status === "running"}
            >
              <Sparkles className="mr-2 h-4 w-4" />
              {searchMut.isPending || statusData?.status === "running" ? "Searching…" : "Run literature search"}
            </Button>
            {statusData?.status === "running" && (
              <div className="space-y-1">
                <Progress value={statusData.progress * 100} />
                <p className="text-xs text-muted-foreground">
                  {(statusData.progress * 100).toFixed(0)}% — {statusData.message ?? "Working…"}
                </p>
              </div>
            )}
          </CardContent>
        </Card>

        {results?.success ? (
          <Card>
            <CardHeader>
              <div className="flex items-center justify-between">
                <CardTitle className="flex items-center gap-2 text-base">
                  <BookOpen className="h-4 w-4" /> Results
                </CardTitle>
                <div className="flex gap-2">
                  <Button size="sm" onClick={usePeaksForFit} disabled={!results.peaks?.length}>
                    <Copy className="mr-1.5 h-3.5 w-3.5" /> Use peaks for fitting
                  </Button>
                  <Button size="sm" variant="outline" onClick={() => clearMut.mutate()}>
                    Clear
                  </Button>
                </div>
              </div>
            </CardHeader>
            <CardContent className="space-y-4">
              {results.analysis && (
                <div>
                  <p className="mb-1 text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                    Analysis
                  </p>
                  <pre className="max-h-60 overflow-auto whitespace-pre-wrap rounded-md border bg-muted/20 p-3 text-xs">
                    {results.analysis}
                  </pre>
                </div>
              )}
              {results.peaks?.length > 0 && (
                <div>
                  <p className="mb-1 text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                    Peaks ({results.peaks.length})
                  </p>
                  <div className="overflow-x-auto">
                    <table className="w-full text-sm">
                      <thead className="border-b text-xs uppercase text-muted-foreground">
                        <tr>
                          <th className="pb-2 text-right">Position (cm⁻¹)</th>
                          <th className="pb-2 text-left">Assignment</th>
                          <th className="pb-2 text-right">Intensity</th>
                          <th className="pb-2 text-right">Width</th>
                        </tr>
                      </thead>
                      <tbody className="font-mono">
                        {results.peaks.map((p: PeakInfo, i) => (
                          <tr key={i} className="border-b border-border/40">
                            <td className="py-1 text-right">{p.position?.toFixed?.(1) ?? p.position}</td>
                            <td className="py-1 font-sans">{p.assignment ?? "—"}</td>
                            <td className="py-1 text-right">{p.height?.toFixed?.(0) ?? "—"}</td>
                            <td className="py-1 text-right">{p.width?.toFixed?.(1) ?? "—"}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
              {results.publications?.length > 0 && (
                <div>
                  <p className="mb-1 text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                    Publications ({results.publications.length})
                  </p>
                  <ul className="space-y-1 text-xs">
                    {results.publications.slice(0, 10).map((pub: any, i) => (
                      <li key={i} className="rounded border bg-muted/20 p-2">
                        <p className="font-medium">{String(pub.title ?? "Unknown")}</p>
                        {pub.authors && <p className="text-muted-foreground">{String(pub.authors)}</p>}
                        {pub.url && (
                          <a
                            href={String(pub.url)}
                            target="_blank"
                            rel="noreferrer"
                            className="text-primary hover:underline"
                          >
                            Open →
                          </a>
                        )}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </CardContent>
          </Card>
        ) : (
          !statusData && (
            <EmptyState
              icon={BookOpen}
              title="No search results yet"
              description="Save your Claude API key and start a search above."
            />
          )
        )}
      </Section>
    </div>
  );
}
