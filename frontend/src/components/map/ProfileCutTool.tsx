import { useState } from "react";
import { useQuery, useMutation } from "@tanstack/react-query";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Select, SelectTrigger, SelectValue, SelectContent, SelectItem } from "@/components/ui/select";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { Label } from "@/components/ui/label";
import { Button } from "@/components/ui/button";
import { NumberInput } from "@/components/common/NumberInput";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { getMapResults } from "@/api/map";
import { getProfileCutPlot } from "@/api/visualization";
import type { PlotlyJSON } from "@/types/api";

export function ProfileCutTool({ parameters }: { parameters: string[] }) {
  const [parameter, setParameter] = useState<string>(parameters[0] ?? "");
  const [direction, setDirection] = useState<"vertical" | "horizontal">("vertical");
  const [xCoord, setXCoord] = useState<number>(0);
  const [yCoord, setYCoord] = useState<number>(0);
  const [plot, setPlot] = useState<PlotlyJSON | null>(null);

  const { data: results } = useQuery({ queryKey: ["map", "results"], queryFn: getMapResults });

  const generateMut = useMutation({
    mutationFn: async () => {
      if (!results) return null;
      let points: [number, number][];
      if (direction === "vertical") {
        points = [
          [xCoord, results.y_values[0]],
          [xCoord, results.y_values[results.y_values.length - 1]],
        ];
      } else {
        points = [
          [results.x_values[0], yCoord],
          [results.x_values[results.x_values.length - 1], yCoord],
        ];
      }
      return getProfileCutPlot({ parameter, points, num_samples: 100 });
    },
    onSuccess: (r) => r && setPlot(r),
  });

  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-base">Profile cut</CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="grid gap-3 md:grid-cols-4">
          <div>
            <Label className="text-xs">Parameter</Label>
            <Select value={parameter} onValueChange={setParameter}>
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {parameters.map((p) => (
                  <SelectItem key={p} value={p}>
                    {p}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          <div>
            <Label className="text-xs">Direction</Label>
            <RadioGroup
              value={direction}
              onValueChange={(v) => setDirection(v as any)}
              className="flex gap-4 pt-2"
            >
              <div className="flex items-center gap-1.5">
                <RadioGroupItem value="vertical" id="pc-v" />
                <Label htmlFor="pc-v" className="font-normal">Vertical</Label>
              </div>
              <div className="flex items-center gap-1.5">
                <RadioGroupItem value="horizontal" id="pc-h" />
                <Label htmlFor="pc-h" className="font-normal">Horizontal</Label>
              </div>
            </RadioGroup>
          </div>
          {direction === "vertical" ? (
            <div>
              <Label className="text-xs">X coordinate</Label>
              <NumberInput value={xCoord} onChange={setXCoord} step={0.1} precision={1} />
            </div>
          ) : (
            <div>
              <Label className="text-xs">Y coordinate</Label>
              <NumberInput value={yCoord} onChange={setYCoord} step={0.1} precision={1} />
            </div>
          )}
          <div className="flex items-end">
            <Button onClick={() => generateMut.mutate()} disabled={generateMut.isPending} className="w-full">
              Generate
            </Button>
          </div>
        </div>
        <PlotlyChart figure={plot} height={420} />
      </CardContent>
    </Card>
  );
}
