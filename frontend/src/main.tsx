import ReactDOM from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Toaster } from "sonner";

import App from "./App";
import { MapProgressWidget } from "./components/layout/MapProgressWidget";
import { NextStepPopup } from "./components/layout/NextStepPopup";
import { ThemeProvider } from "./providers/ThemeProvider";
import { SessionProvider } from "./providers/SessionProvider";
import "./index.css";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: 1,
      refetchOnWindowFocus: false,
      refetchOnMount: true,
      refetchOnReconnect: false,
      staleTime: 2 * 60_000, // 2 minutes — keeps data fresh across page navigations
      gcTime: 10 * 60_000,
    },
    mutations: {
      retry: 0,
    },
  },
});

ReactDOM.createRoot(document.getElementById("root")!).render(
  <ThemeProvider defaultTheme="system" storageKey="ramanlab-theme">
    <QueryClientProvider client={queryClient}>
      <SessionProvider>
        <BrowserRouter>
          <App />
          <MapProgressWidget />
          <NextStepPopup />
          <Toaster richColors position="bottom-right" />
        </BrowserRouter>
      </SessionProvider>
    </QueryClientProvider>
  </ThemeProvider>,
);
