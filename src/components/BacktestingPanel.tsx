import React, { useState } from 'react';
import { Play } from 'lucide-react';
import type { BacktestResponse } from '../types/engine';

interface BacktestingPanelProps {
  totalRounds: number;
  backtest: BacktestResponse | null;
  running: boolean;
  onRunBacktest: (warmup: number, maxSteps: number) => Promise<void>;
}

export const BacktestingPanel: React.FC<BacktestingPanelProps> = ({
  totalRounds,
  backtest,
  running,
  onRunBacktest,
}) => {
  const [warmup, setWarmup] = useState(25);
  const [maxSteps, setMaxSteps] = useState(120);

  return (
    <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-100">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Backtesting Walk-Forward e Validação Temporal
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Simulação sequencial sem data leakage: cada previsão usa apenas dados anteriores e é comparada com referências matemáticas
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <label className="flex items-center gap-1.5 text-xs text-slate-600">
            Warmup:
            <input
              type="number"
              min={15}
              max={150}
              value={warmup}
              onChange={(e) => setWarmup(Number(e.target.value) || 25)}
              className="w-16 px-2 py-1 font-mono-tabular bg-slate-50 border border-slate-300 rounded-md"
            />
          </label>
          <label className="flex items-center gap-1.5 text-xs text-slate-600">
            Passos máx.:
            <input
              type="number"
              min={10}
              max={400}
              value={maxSteps}
              onChange={(e) => setMaxSteps(Number(e.target.value) || 120)}
              className="w-16 px-2 py-1 font-mono-tabular bg-slate-50 border border-slate-300 rounded-md"
            />
          </label>
          <button
            type="button"
            disabled={running || totalRounds < 25}
            onClick={() => onRunBacktest(warmup, maxSteps)}
            className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 rounded-lg transition-colors whitespace-nowrap shrink-0 disabled:opacity-40"
          >
            <Play className="w-3.5 h-3.5" />
            {running ? 'A executar validação...' : 'Executar Walk-Forward'}
          </button>
        </div>
      </div>

      {totalRounds < 25 && (
        <div className="p-4 bg-slate-50 border border-slate-200 rounded-lg text-xs text-slate-600">
          São necessárias pelo menos 25 rondas registadas no histórico para executar uma validação temporal walk-forward fiável (atual: {totalRounds}).
        </div>
      )}

      {backtest && !backtest.ok && (
        <div className="p-4 bg-amber-50 border border-amber-200 rounded-lg text-xs text-amber-900">
          {backtest.message}
        </div>
      )}

      {backtest && backtest.ok && (
        <div className="space-y-5">
          {/* Reference Baselines */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
            {backtest.baselines.theoretical_bac_bo && (
              <div className="p-4 bg-slate-50 border border-slate-200 rounded-lg">
                <div className="font-semibold text-slate-800">
                  {backtest.baselines.theoretical_bac_bo.name}
                </div>
                <div className="mt-2 flex flex-wrap gap-4 font-mono-tabular text-slate-700">
                  <span>Acerto esp. P/B: {backtest.baselines.theoretical_bac_bo.expected_pb_pct}%</span>
                  <span>Obs. melhor lado: {backtest.baselines.theoretical_bac_bo.hit_rate}%</span>
                  <span>Log Loss: {backtest.baselines.theoretical_bac_bo.log_loss}</span>
                  <span>Brier: {backtest.baselines.theoretical_bac_bo.brier_score}</span>
                </div>
              </div>
            )}
            {backtest.baselines.majority_class && (
              <div className="p-4 bg-slate-50 border border-slate-200 rounded-lg">
                <div className="font-semibold text-slate-800">
                  {backtest.baselines.majority_class.name}
                </div>
                <div className="mt-2 flex flex-wrap gap-4 font-mono-tabular text-slate-700">
                  <span>Passos avaliados: {backtest.steps_evaluated}</span>
                  <span>Acerto: {backtest.baselines.majority_class.hit_rate}%</span>
                  <span>Log Loss: {backtest.baselines.majority_class.log_loss}</span>
                  <span>Brier: {backtest.baselines.majority_class.brier_score}</span>
                </div>
              </div>
            )}
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b border-slate-200 text-xs text-slate-500">
                  <th className="py-2 pr-4 font-medium">Estratégia</th>
                  <th className="py-2 px-3 font-medium text-right">Avaliadas</th>
                  <th className="py-2 px-3 font-medium text-right">Abstenções</th>
                  <th className="py-2 px-3 font-medium text-right">Taxa Acerto</th>
                  <th className="py-2 px-3 font-medium text-right">IC 95%</th>
                  <th className="py-2 px-3 font-medium text-right">Log Loss</th>
                  <th className="py-2 px-3 font-medium text-right">Brier</th>
                  <th className="py-2 px-3 font-medium text-right">ECE</th>
                  <th className="py-2 pl-3 font-medium text-right">Supera Ref. (p&lt;0.05)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {backtest.strategies.map((s) => (
                  <tr key={s.strategy_id} className="hover:bg-slate-50">
                    <td className="py-2 pr-4 font-medium text-slate-900">{s.strategy_name}</td>
                    <td className="py-2 px-3 text-right font-mono-tabular text-slate-700">{s.evaluated}</td>
                    <td className="py-2 px-3 text-right font-mono-tabular text-slate-500">{s.abstained}</td>
                    <td className="py-2 px-3 text-right font-mono-tabular font-semibold text-slate-900">
                      {s.evaluated > 0 ? `${s.hit_rate.toFixed(2)}%` : '—'}
                    </td>
                    <td className="py-2 px-3 text-right font-mono-tabular text-xs text-slate-600">
                      {s.evaluated > 0 ? `[${s.ci_95_low_pct.toFixed(1)}–${s.ci_95_high_pct.toFixed(1)}%]` : '—'}
                    </td>
                    <td className="py-2 px-3 text-right font-mono-tabular text-slate-700">
                      {s.log_loss !== null ? s.log_loss.toFixed(4) : '—'}
                    </td>
                    <td className="py-2 px-3 text-right font-mono-tabular text-slate-700">
                      {s.brier_score !== null ? s.brier_score.toFixed(4) : '—'}
                    </td>
                    <td className="py-2 px-3 text-right font-mono-tabular text-slate-700">
                      {s.ece !== null ? s.ece.toFixed(4) : '—'}
                    </td>
                    <td className="py-2 pl-3 text-right font-mono-tabular text-xs">
                      {s.statistically_beats_reference ? (
                        <span className="text-emerald-700 font-semibold">
                          Sim (p={s.p_value_vs_theoretical})
                        </span>
                      ) : (
                        <span className="text-slate-500">
                          Não (p={s.p_value_vs_theoretical})
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
};
