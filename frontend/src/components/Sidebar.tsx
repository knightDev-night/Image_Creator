import { useState } from "react";
import { NavLink } from "react-router-dom";
import { useApp } from "../AppContext";
import { Button } from "./ui";
import { PolicyDialog } from "./PolicyDialog";

export function Sidebar({ open, onNavigate }: { open: boolean; onNavigate: () => void }) {
  const { health, healthError, hasKey, setKeyDialogOpen } = useApp();
  const [policyOpen, setPolicyOpen] = useState(false);

  const worker = health?.worker;
  const state = healthError ? "down" : !health ? "loading" : worker?.online ? "up" : "warn";
  const stateText =
    state === "down"
      ? "Backend unreachable"
      : state === "loading"
        ? "Checking…"
        : worker?.online
          ? "Worker online"
          : "Worker offline";

  return (
    <nav className={`sidebar ${open ? "sidebar-open" : ""}`} aria-label="Main">
      <div className="brand">
        <span className="brand-mark" aria-hidden="true" />
        <span>Image_Creator</span>
      </div>

      <ul className="nav-list">
        <li>
          <NavLink to="/" end className="nav-item" onClick={onNavigate}>
            <span aria-hidden="true">✦</span> Creating Image
          </NavLink>
        </li>
        <li>
          <NavLink to="/train" className="nav-item" onClick={onNavigate}>
            <span aria-hidden="true">◈</span> Training Model
          </NavLink>
        </li>
      </ul>

      <section className="status-card" aria-label="System status">
        <div className="status-row">
          <span className={`dot dot-${state}`} aria-hidden="true" />
          <strong>{stateText}</strong>
        </div>
        {health && (
          <dl className="status-list">
            <div>
              <dt>Runtime</dt>
              <dd>
                {health.runtime}
                {health.simulated && <span className="badge badge-sim">Simulated</span>}
              </dd>
            </div>
            {worker?.device && (
              <div>
                <dt>Device</dt>
                <dd>{worker.device}</dd>
              </div>
            )}
            {!worker?.device && health.hardware.gpus[0] && (
              <div>
                <dt>GPU</dt>
                <dd>
                  {health.hardware.gpus[0].name} · {health.hardware.gpus[0].total_vram_gb} GB
                </dd>
              </div>
            )}
            <div>
              <dt>Queue</dt>
              <dd>
                {health.queue.running} running · {health.queue.queued} queued
              </dd>
            </div>
            <div>
              <dt>Disk free</dt>
              <dd className={health.storage.free_gb < health.storage.min_free_gb ? "text-danger" : ""}>
                {health.storage.free_gb} GB
              </dd>
            </div>
          </dl>
        )}
        {health && !worker?.online && (
          <p className="status-help">
            Start it with <code>python -m image_creator.worker</code>. Jobs stay queued until it runs.
          </p>
        )}
      </section>

      <div className="sidebar-foot">
        <Button variant="ghost" size="sm" onClick={() => setKeyDialogOpen(true)}>
          {hasKey ? "🔑 API key set" : "🔑 Set API key"}
        </Button>
        <Button variant="ghost" size="sm" onClick={() => setPolicyOpen(true)}>
          Content policy
        </Button>
        <a className="btn btn-ghost btn-sm" href="/api/docs" target="_blank" rel="noreferrer">
          API docs ↗
        </a>
      </div>
      <PolicyDialog open={policyOpen} onClose={() => setPolicyOpen(false)} />
    </nav>
  );
}
