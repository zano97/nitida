/**
 * An analysis as a cube of data: on top the map seen from above, on the side the spectrum.
 * The numbers come with the list of the workspaces (see backend/services/preview.py).
 */
import { useMemo } from "react";
import type { WorkspacePreview } from "@/api/workspaces";
import { cn } from "@/lib/utils";

const VIRIDIS = [
  [68, 1, 84], [71, 45, 123], [59, 82, 139], [44, 114, 142], [33, 145, 140], [40, 174, 128], [94, 201, 98], [173, 220, 48],
  [253, 231, 37],
];

function colour(value: number): string {
  const place = (value / 255) * (VIRIDIS.length - 1);
  const [from, to] = [VIRIDIS[Math.floor(place)], VIRIDIS[Math.ceil(place)]];
  return `rgb(${from.map((c, i) => Math.round(c + (to[i] - c) * (place % 1)))})`;
}

/** Two hexadecimal digits each, 0 = nothing was measured there. */
const levels = (text: string) => (text.match(/../g) ?? []).map((pair) => parseInt(pair, 16));

function picture({ columns, cells }: NonNullable<WorkspacePreview["map"]>): string | undefined {
  const values = levels(cells);
  const size = 8;     // of a cell: large enough to stay sharp when the browser smooths the picture
  const canvas = document.createElement("canvas");
  canvas.width = columns * size;
  canvas.height = (values.length / columns) * size;
  const context = canvas.getContext("2d");
  if (!context) return undefined;
  values.forEach((value, i) => {
    if (!value) return;
    context.fillStyle = colour(value);
    context.fillRect((i % columns) * size, Math.floor(i / columns) * size, size, size);
  });
  return canvas.toDataURL();
}

function curve(text: string): string {
  const values = levels(text);
  const step = 100 / Math.max(values.length - 1, 1);
  return values.map((value, i) => `${i ? "L" : "M"}${(10 + i * step).toFixed(1)} ${(108 - value * 0.33).toFixed(1)}`).join("");
}

/** `progress`: a map analysis is running. `blank`: the place for a new analysis. */
export function DataCube({ preview, progress, blank = false }: {
  preview?: WorkspacePreview | null;
  progress?: number;
  blank?: boolean;
}) {
  const map = useMemo(() => preview?.map && picture(preview.map), [preview?.map]);
  const line = useMemo(() => preview?.spectrum && curve(preview.spectrum), [preview?.spectrum]);
  return (
    <div className={cn("cube", blank && "blank")} aria-hidden>
      <svg viewBox="-2 -2 212 244">
        <path className="cube-top" d="M0 60 104 0 208 60 104 120Z" />
        <path className="cube-left" d="M0 60 104 120V240L0 180Z" />
        <path className="cube-right" d="M104 120 208 60V180L104 240Z" />
        {/* A hundred units along each edge of the top; x to the lower right, y to the upper right. */}
        <g transform="matrix(1.04 .6 -1.04 .6 104 0)">
          {map && <image href={map} x="7" y="7" width="86" height="86" />}
          {progress !== undefined && <rect className="cube-progress" width="100" height={100 * progress} />}
        </g>
        {blank && <path className="cube-plus" d="M104 45V75M86 60H122" />}
        {line && (
          <g transform="matrix(.8667 .5 0 1 0 60)">
            <path className="cube-area" d={`${line}V110H10Z`} />
            <path className="cube-line" d={line} />
          </g>
        )}
      </svg>
    </div>
  );
}
