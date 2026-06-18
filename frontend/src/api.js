// Thin API client. In dev, Vite proxies /api -> backend, so relative paths just work.
// Set VITE_API_BASE to point at an absolute backend URL if not using the proxy.
const BASE = import.meta.env.VITE_API_BASE || "";

async function jget(path) {
  const res = await fetch(`${BASE}${path}`);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json();
}

export async function getHealth() {
  return jget("/api/health");
}

export async function getSample() {
  return jget("/api/sample");
}

export async function runResearch(question, criticEnabled = true, maxSubquestions = 4) {
  const res = await fetch(`${BASE}/api/research`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, critic_enabled: criticEnabled, max_subquestions: maxSubquestions }),
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`Research failed: ${res.status} ${detail}`);
  }
  return res.json();
}
