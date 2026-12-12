import type { BacktestResponse, DashboardResponse } from '../types/engine';

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `Erro HTTP ${res.status}`;
    try {
      const data = await res.json();
      if (data?.detail) msg = String(data.detail);
    } catch {
      // ignore parse failure
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export async function fetchDashboard(barLimit = 100): Promise<DashboardResponse> {
  const res = await fetch(`/api/dashboard?bar_limit=${barLimit}`);
  return handleJson<DashboardResponse>(res);
}

export async function postResult(payload: {
  outcome: 'P' | 'B' | 'T';
  player_dice?: number;
  banker_dice?: number;
}): Promise<{ dashboard: DashboardResponse }> {
  const res = await fetch('/api/results', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return handleJson<{ dashboard: DashboardResponse }>(res);
}

export async function postBulkResults(sequence: string): Promise<{
  imported_count: number;
  dashboard: DashboardResponse;
}> {
  const res = await fetch('/api/results/bulk', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      sequence,
      source: 'bulk_import',
      generate_sequential_predictions: true,
    }),
  });
  return handleJson<{ imported_count: number; dashboard: DashboardResponse }>(res);
}

export async function importScreenshotSample(): Promise<{
  imported_count: number;
  dashboard: DashboardResponse;
}> {
  const res = await fetch('/api/results/import-sample', { method: 'POST' });
  return handleJson<{ imported_count: number; dashboard: DashboardResponse }>(res);
}

export async function correctRound(
  position: number,
  newOutcome: 'P' | 'B' | 'T',
  reason: string
): Promise<{ dashboard: DashboardResponse }> {
  const res = await fetch(`/api/results/${position}/correct`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ new_outcome: newOutcome, reason }),
  });
  return handleJson<{ dashboard: DashboardResponse }>(res);
}

export async function runBacktest(
  warmup = 25,
  maxSteps = 120
): Promise<BacktestResponse> {
  const res = await fetch('/api/backtest', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ warmup, max_steps: maxSteps }),
  });
  return handleJson<BacktestResponse>(res);
}

export async function resetEngine(): Promise<{ dashboard: DashboardResponse }> {
  const res = await fetch('/api/reset', { method: 'POST' });
  return handleJson<{ dashboard: DashboardResponse }>(res);
}
