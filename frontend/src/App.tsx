import { Routes, Route, Navigate } from "react-router-dom";
import { AppShell } from "@/components/layout/AppShell";
import { LicenseGate } from "@/components/licensing/LicenseGate";
import { DataPage } from "@/pages/DataPage";
import { BackgroundPage } from "@/pages/BackgroundPage";
import { CropPage } from "@/pages/CropPage";
import { FitPage } from "@/pages/FitPage";
import { MapPage } from "@/pages/MapPage";
import { MultivariatePage } from "@/pages/MultivariatePage";
import { AIPage } from "@/pages/AIPage";
import { SettingsPage } from "@/pages/SettingsPage";

export default function App() {
  return (
    <LicenseGate>
      <Routes>
        <Route element={<AppShell />}>
          <Route index element={<DataPage />} />
          <Route path="background" element={<BackgroundPage />} />
          <Route path="crop" element={<CropPage />} />
          <Route path="fit" element={<FitPage />} />
          <Route path="map" element={<MapPage />} />
          <Route path="multivariate" element={<MultivariatePage />} />
          <Route path="ai" element={<AIPage />} />
          <Route path="settings" element={<SettingsPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </LicenseGate>
  );
}
