import { useQuery } from "@tanstack/react-query";
import { useLocation, useNavigate } from "react-router-dom";

import { getDataInfo } from "@/api/data";
import { cn } from "@/lib/utils";
import { isOnPage, nextStep, STEPS, whyNot } from "./steps";

/** The steps of the analysis above the page, for as long as the sidebar shows no names. */
export function StepProgress() {
  const nav = useNavigate();
  const { pathname } = useLocation();
  const { data: info } = useQuery({ queryKey: ["data", "info"], queryFn: getDataInfo, staleTime: 5_000 });
  const next = nextStep(info, pathname);

  return (
    <div className="step-rail">
      <div className="steps">
        {STEPS.map((step, i) => {
          const problem = whyNot(step, info);
          return (
            <button key={step.to} type="button" disabled={!!problem} title={problem ?? undefined} onClick={() => nav(step.to)}
              className={cn("step", info && step.done(info) && "done", isOnPage(step, pathname) && "active")}>
              <span className="dot" />
              <span>0{i + 1} · {step.label}</span>
            </button>
          );
        })}
      </div>
      {next && (
        <button type="button" className="chip accent" onClick={() => nav(next.to)}>Next: {next.label} →</button>
      )}
    </div>
  );
}
