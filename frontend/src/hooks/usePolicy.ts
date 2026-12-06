import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { Policy } from "../api/types";

/** The rules in the server's policy file (policy.json), fetched when `active` turns true; null until loaded. */
export function usePolicy(active = true): Policy | null {
  const [policy, setPolicy] = useState<Policy | null>(null);
  useEffect(() => {
    if (!active) return;
    let live = true;
    api
      .policy()
      .then((p) => live && setPolicy(p))
      .catch(() => undefined);
    return () => {
      live = false;
    };
  }, [active]);
  return policy;
}
