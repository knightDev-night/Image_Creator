import { vi } from "vitest";

export type Handler = (req: { method: string; path: string; body: unknown; headers: Headers }) => unknown;

export interface FakeCall {
  method: string;
  path: string;
  body: unknown;
  auth: string | null;
}

/** Replaces fetch with a tiny router over /api/v1. Handlers return a JSON body, or a Response for full control. */
export function fakeApi(routes: Record<string, Handler>) {
  const calls: FakeCall[] = [];
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = new URL(String(input), "http://localhost");
    const method = (init.method ?? "GET").toUpperCase();
    const path = url.pathname.replace(/^\/api\/v1/, "");
    const headers = new Headers(init.headers);
    const body = typeof init.body === "string" ? JSON.parse(init.body) : init.body ?? null;
    calls.push({ method, path, body, auth: headers.get("Authorization") });
    const handler = routes[`${method} ${path}`] ?? routes[`${method} ${path}${url.search}`];
    if (!handler) {
      return Response.json({ error: { code: "not_found", message: `No fake for ${method} ${path}` } }, { status: 404 });
    }
    const out = handler({ method, path, body, headers });
    return out instanceof Response ? out : Response.json(out);
  });
  vi.stubGlobal("fetch", fetchMock);
  return { calls, fetchMock };
}
