import { useQuery } from "@tanstack/react-query";
import { exit } from "@tauri-apps/plugin-process";
import { Power } from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { PageHead } from "@/components/ui/PageHead";
import { Panel } from "@/components/ui/Panel";
import { PresetsPanel } from "@/components/common/PresetsPanel";
import { Licences } from "@/components/common/Licences";
import { LicensePanel } from "@/components/licensing/LicensePanel";
import { getCurrentSettings } from "@/api/settings";
import { shutdownApp } from "@/api/system";
import { ENGINE_NAMES, plain, SHAPE_NAMES } from "@/components/map/modelText";
import { openExternal } from "@/lib/licenseStore";
import { enabledPeaks } from "@/lib/peakModel";
import { useAppStore } from "@/store/appStore";

const SOURCE = "https://github.com/zano97/nitida";

/** As when its window is closed: the shell stops the engine, which saves the open analyses first.
 *  window.close() is not enough: a Mac ignores it in a window that the page has not opened itself. */
async function quit() {
  try {
    if ("__TAURI_INTERNALS__" in window) return await exit(0);
    await shutdownApp();
    toast.success("Nitida is closing…");
    setTimeout(() => window.close(), 500);
  } catch {
    toast.error("Nitida could not quit. Close its window instead.");
  }
}

/** What a preset saved now would contain: the preparation of the spectra as the engine does it, whatever
 *  the pages show and have not applied, and the peak table of the Fit page. */
function CurrentAnalysis() {
  const s = useAppStore();
  const { data: used } = useQuery({
    queryKey: ["data", "settings"], queryFn: () => getCurrentSettings({}), staleTime: 0,
  });
  const background = used?.background_subtraction;
  const { method = "None", degree } = background?.enabled ? background.params ?? {} : {};
  const crop = used?.spectrum_cropping;
  const inFit = enabledPeaks(s.peaks).length;
  const rows: [string, string][] = [
    ["Cosmic rays", used?.cosmic_ray_removal === false ? "left in" : "removed"],
    ["Background", method === "None" ? "none" : method === "polynomial" ? `polynomial, degree ${degree}` : method],
    ["Excluded regions", background?.excluded_regions?.map(([a, b]) => `${plain(a)}–${plain(b)}`).join(", ") || "none"],
    ["Crop", crop?.enabled && Array.isArray(crop.params) ? `${crop.params.map((v) => plain(v)).join(" – ")} cm⁻¹` : "full spectrum"],
    ["Peaks", !s.peaks.length ? "none"
      : inFit === s.peaks.length ? String(inFit) : `${s.peaks.length}, ${inFit} of them in the fit`],
    ["Limits", s.useRigidConstraints ? "rigid" : `free, ± ${s.maxShift ?? "automatic"}${s.maxShift === null ? "" : " cm⁻¹"}`],
    ["Peak shape", SHAPE_NAMES[s.peakShape]],
    ["Fitting engine", ENGINE_NAMES[s.fitMethod]],
  ];
  return (
    <Panel title="This analysis" sub="What a preset saves">
      <dl className="mono" style={{ fontSize: 12 }}>
        {rows.map(([name, value]) => (
          <div key={name} className="flex items-center justify-between gap-4 border-b py-2.5 last:border-b-0">
            <dt style={{ color: "var(--ink-muted)" }}>{name}</dt>
            <dd className="text-right" style={{ color: "var(--ink)" }}>{value}</dd>
          </div>
        ))}
      </dl>
    </Panel>
  );
}

export function SettingsPage() {
  return (
    <div className="space-y-6">
      <PageHead
        eyebrow="Tool"
        title="Settings & presets"
        desc="Keep a whole analysis under a name, repeat it on another file, or send it to a colleague."
      />
      <div className="grid items-start gap-5 lg:grid-cols-2">
        <div className="space-y-5">
          <PresetsPanel />
          <CurrentAnalysis />
        </div>
        <div className="space-y-5">
          <LicensePanel />
          <Panel title="About" sub="Build">
            <div className="mono" style={{ fontSize: 11, color: "var(--ink-muted)", lineHeight: 1.8 }}>
              Nitida v{import.meta.env.VITE_APP_VERSION}
              <br />
              Local-first Raman analysis suite
              <br />
              © 2026 Michele Zanotti
              <br />
              <span style={{ color: "var(--accent-ink)" }}>support.nitida@gmail.com</span>
            </div>
            <p className="mt-3" style={{ fontSize: "var(--fs-xs)", color: "var(--ink-muted)", lineHeight: 1.6 }}>
              Nitida is open source. You may use, change and share it under the GNU Affero General Public License,
              version 3. It comes with no warranty.{" "}
              <a href={SOURCE} className="text-accent-ink underline-offset-4 hover:underline"
                onClick={(e) => { e.preventDefault(); void openExternal(SOURCE); }}>
                Source code
              </a>
            </p>
            <div className="mt-4 flex items-center justify-between border-t pt-3.5">
              <Licences />
              <Button
                size="sm"
                variant="outline"
                title="Stop the Nitida engine and close the app"
                onClick={() => void quit()}
              >
                <Power className="h-3.5 w-3.5" /> Quit Nitida
              </Button>
            </div>
          </Panel>
        </div>
      </div>
    </div>
  );
}
