import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { Policy } from "../api/types";
import { Modal, Spinner } from "./ui";

export function PolicyDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const [policy, setPolicy] = useState<Policy | null>(null);
  useEffect(() => {
    if (open && !policy) api.policy().then(setPolicy).catch(() => undefined);
  }, [open, policy]);
  return (
    <Modal open={open} onClose={onClose} title="Content & training policy">
      {!policy ? (
        <Spinner />
      ) : (
        <>
          <p>{policy.usage}</p>
          <ul className="policy-list">
            {policy.rules.map((r) => (
              <li key={r}>{r}</li>
            ))}
          </ul>
          <p className="muted small">{policy.limitations}</p>
        </>
      )}
    </Modal>
  );
}
