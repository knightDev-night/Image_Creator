import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { api, apiKeyStore, onUnauthorized } from "./api/client";
import type { Adapter, Health, ModelInfo } from "./api/types";
import { usePolling } from "./hooks/usePolling";

interface AppState {
  health: Health | null;
  healthError: boolean;
  models: ModelInfo[];
  adapters: Adapter[];
  hasKey: boolean;
  keyDialogOpen: boolean;
  setKeyDialogOpen: (open: boolean) => void;
  saveKey: (key: string) => void;
  refreshModels: () => Promise<void>;
  refreshAdapters: () => Promise<void>;
  announce: (msg: string) => void;
}

const Ctx = createContext<AppState | null>(null);

export function AppProvider({ children }: { children: ReactNode }) {
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState(false);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [adapters, setAdapters] = useState<Adapter[]>([]);
  const [hasKey, setHasKey] = useState(() => !!apiKeyStore.get());
  const [keyDialogOpen, setKeyDialogOpen] = useState(() => !apiKeyStore.get());
  const [announcement, setAnnouncement] = useState("");

  const announce = useCallback((msg: string) => {
    // Clear then set so repeated identical messages are still announced.
    setAnnouncement("");
    window.setTimeout(() => setAnnouncement(msg), 50);
  }, []);

  const refreshHealth = useCallback(async () => {
    try {
      setHealth(await api.health());
      setHealthError(false);
    } catch {
      setHealthError(true);
    }
  }, []);

  const refreshModels = useCallback(async () => {
    if (!apiKeyStore.get()) return;
    try {
      setModels(await api.models());
    } catch {
      /* 401 handled globally */
    }
  }, []);

  const refreshAdapters = useCallback(async () => {
    if (!apiKeyStore.get()) return;
    try {
      setAdapters((await api.listAdapters({ limit: 100 })).items);
    } catch {
      /* ignore */
    }
  }, []);

  const saveKey = useCallback(
    (key: string) => {
      apiKeyStore.set(key);
      setHasKey(!!key);
      setKeyDialogOpen(false);
      void refreshModels();
      void refreshAdapters();
    },
    [refreshModels, refreshAdapters],
  );

  useEffect(() => {
    void refreshHealth();
    void refreshModels();
    void refreshAdapters();
    return onUnauthorized(() => {
      setHasKey(false);
      setKeyDialogOpen(true);
    });
  }, [refreshHealth, refreshModels, refreshAdapters]);

  usePolling(refreshHealth, 5000);
  // Model readiness depends on worker state; refresh occasionally.
  usePolling(refreshModels, 15000, hasKey);

  const value = useMemo(
    () => ({
      health,
      healthError,
      models,
      adapters,
      hasKey,
      keyDialogOpen,
      setKeyDialogOpen,
      saveKey,
      refreshModels,
      refreshAdapters,
      announce,
    }),
    [health, healthError, models, adapters, hasKey, keyDialogOpen, saveKey, refreshModels, refreshAdapters, announce],
  );

  return (
    <Ctx.Provider value={value}>
      {children}
      <div className="sr-only" aria-live="polite" aria-atomic="true">
        {announcement}
      </div>
    </Ctx.Provider>
  );
}

export function useApp(): AppState {
  const v = useContext(Ctx);
  if (!v) throw new Error("useApp outside AppProvider");
  return v;
}
