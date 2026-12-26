import ReactDOM from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import { QueryClientProvider } from "@tanstack/react-query";
import { Toaster } from "sonner";

import App from "./App";
import { EngineGate } from "./components/layout/EngineGate";
import { queryClient } from "./lib/queryClient";
import { stopStrayFiles } from "./lib/strayFiles";
import { ThemeProvider, useTheme } from "./providers/ThemeProvider";
import { SessionProvider } from "./providers/SessionProvider";
import "./index.css";

const Messages = () => <Toaster richColors position="bottom-right" theme={useTheme().theme} />;

stopStrayFiles();

ReactDOM.createRoot(document.getElementById("root")!).render(
  <ThemeProvider defaultTheme="system" storageKey="nitida-theme">
    <QueryClientProvider client={queryClient}>
      <EngineGate>
        <SessionProvider>
          <BrowserRouter>
            <App />
            <Messages />
          </BrowserRouter>
        </SessionProvider>
      </EngineGate>
    </QueryClientProvider>
  </ThemeProvider>,
);
