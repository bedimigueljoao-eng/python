import React, { useMemo, useState } from 'react';
import { ArrowUpDown } from 'lucide-react';
import type {
  EnsembleState,
  StrategyDiagnostic,
  StrategyPerformance,
} from '../types/engine';

interface StrategiesComparisonProps {
  rows: StrategyPerformance[];
  diagnostics: StrategyDiagnostic[];
  ensemble: EnsembleState;
}

type SortKey =
  | 'hit_rate'
  | 'log_loss'
  | 'brier_score'
  | 'recent_20_hit_rate'
  | 'evaluated_predictions';

export const StrategiesComparison: React.FC<StrategiesComparisonProps> = ({
  rows,
  diagnostics,
  ensemble,
}) => {
  const [sortBy, setSortBy] = useState<SortKey>('hit_rate');
  const [selectedDiagId, setSelectedDiagId] = useState<string>('historical_frequency');

  const sortedRows = useMemo(() => {
    const copy = [...rows];
    copy.sort((a, b) => {
      if (sortBy === 'log_loss') {
        const av = a.log_loss ?? 999;
        const bv = b.log_loss ?? 999;
        return av - bv;
      }
      if (sortBy === 'brier_score') {
        const av = a.brier_score ?? 999;
        const bv = b.brier_score ?? 999;
        return av - bv;
      }
      if (sortBy === 'recent_20_hit_rate') {
        return b.recent_20_hit_rate - a.recent_20_hit_rate;
      }
      if (sortBy === 'evaluated_predictions') {
        return b.evaluated_predictions - a.evaluated_predictions;
      }
      // hit_rate: prioritize sample sufficiency when rates tie or sample is tiny
      if (a.sample_sufficient !== b.sample_sufficient) {
        return a.sample_sufficient ? -1 : 1;
      }
      return b.hit_rate - a.hit_rate;
    });
    return copy;
  }, [rows, sortBy]);

  const activeDiag =
    diagnostics.find((d) => d.model_id === selectedDiagId) ?? diagnostics[0] ?? null;

  return (
    <section className="space-y-6">
      {/* Comparative Table */}
      <div className="bg-white border border-slate-200 rounded-xl p-6">
        <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-100">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Desempenho Individual das Estratégias
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Métricas reais calculadas exclusivamente sobre previsões avaliadas · Mínimo de 20 avaliações para validação estatística
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-xs text-slate-500 mr-1 inline-flex items-center gap-1">
              <ArrowUpDown className="w-3.5 h-3.5" /> Ordenar:
            </span>
            {(
              [
                ['hit_rate', 'Maior Acerto'],
                ['log_loss', 'Menor Log Loss'],
                ['brier_score', 'Menor Brier'],
                ['recent_20_hit_rate', 'Melhor Recente (20)'],
                ['evaluated_predictions', 'Mais Avaliações'],
              ] as Array<[SortKey, string]>
            ).map(([k, label]) => (
              <button
                key={k}
                type="button"
                onClick={() => setSortBy(k)}
                className={`px-2.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  sortBy === k
                    ? 'bg-slate-900 text-white'
                    : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left border-collapse text-sm">
            <thead>
              <tr className="border-b border-slate-200 text-xs text-slate-500">
                <th className="py-2.5 pr-4 font-medium">Estratégia</th>
                <th className="py-2.5 px-3 font-medium text-right">Previsões</th>
                <th className="py-2.5 px-3 font-medium text-right">Acertos</th>
                <th className="py-2.5 px-3 font-medium text-right">Erros</th>
                <th className="py-2.5 px-3 font-medium text-right">Taxa de Acerto</th>
                <th className="py-2.5 px-3 font-medium text-right">Recente (20)</th>
                <th className="py-2.5 px-3 font-medium text-right">Log Loss</th>
                <th className="py-2.5 px-3 font-medium text-right">Brier Score</th>
                <th className="py-2.5 pl-3 font-medium text-right">Amostra / IC 95%</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {sortedRows.map((row) => (
                <tr
                  key={row.strategy_id}
                  className={`hover:bg-slate-50 transition-colors ${
                    row.strategy_id === 'ensemble' ? 'bg-slate-50/70 font-medium' : ''
                  }`}
                >
                  <td className="py-2.5 pr-4 text-slate-900">{row.strategy_name}</td>
                  <td className="py-2.5 px-3 text-right font-mono-tabular text-slate-700">
                    {row.evaluated_predictions}
                  </td>
                  <td className="py-2.5 px-3 text-right font-mono-tabular text-emerald-700 font-semibold">
                    {row.hits}
                  </td>
                  <td className="py-2.5 px-3 text-right font-mono-tabular text-red-600 font-semibold">
                    {row.misses}
                  </td>
                  <td className="py-2.5 px-3 text-right font-mono-tabular text-slate-900 font-semibold">
                    {row.evaluated_predictions > 0 ? `${row.hit_rate.toFixed(2)}%` : '—'}
                  </td>
                  <td className="py-2.5 px-3 text-right font-mono-tabular text-slate-700">
                    {row.recent_20_evaluated > 0 ? `${row.recent_20_hit_rate.toFixed(1)}%` : '—'}
                  </td>
                  <td className="py-2.5 px-3 text-right font-mono-tabular text-slate-700">
                    {row.log_loss !== null ? row.log_loss.toFixed(4) : '—'}
                  </td>
                  <td className="py-2.5 px-3 text-right font-mono-tabular text-slate-700">
                    {row.brier_score !== null ? row.brier_score.toFixed(4) : '—'}
                  </td>
                  <td className="py-2.5 pl-3 text-right text-xs font-mono-tabular">
                    {row.evaluated_predictions === 0 ? (
                      <span className="text-slate-400">Sem dados</span>
                    ) : row.sample_sufficient ? (
                      <span className="text-emerald-700">
                        Validada [{row.ci_95_low_pct.toFixed(0)}–{row.ci_95_high_pct.toFixed(0)}%]
                      </span>
                    ) : (
                      <span className="text-amber-700">
                        Insuficiente (n={row.evaluated_predictions})
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Deep Strategy Inspector (All 8 Strategies + Adaptive Weights) */}
      <div className="bg-white border border-slate-200 rounded-xl p-6">
        <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-100">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Diagnóstico Técnico por Estratégia
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Inspeção detalhada de probabilidades condicionais, suporte amostral, testes de hipóteses e pesos adaptativos
            </p>
          </div>
        </div>

        <div className="mt-4 flex flex-wrap gap-1.5 pb-4 border-b border-slate-100">
          {diagnostics.map((d) => (
            <button
              key={d.model_id}
              type="button"
              onClick={() => setSelectedDiagId(d.model_id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                activeDiag?.model_id === d.model_id
                  ? 'bg-slate-900 text-white'
                  : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
              }`}
            >
              {d.model_name}
            </button>
          ))}
        </div>

        {activeDiag && (
          <div className="mt-5 grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-5 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-slate-900">{activeDiag.model_name}</h3>
                <span className="text-xs font-mono-tabular text-slate-500">
                  Amostra: {activeDiag.data_used} rondas
                </span>
              </div>
              <p className="text-xs text-slate-600 leading-relaxed">{activeDiag.justification}</p>

              <div className="grid grid-cols-2 gap-3 pt-2 text-xs">
                <div className="p-3 bg-slate-50 border border-slate-200 rounded-lg">
                  <div className="text-slate-500">Previsão Atual</div>
                  <div className="mt-1 font-mono-tabular font-bold text-slate-900">
                    {activeDiag.prediction}
                  </div>
                </div>
                <div className="p-3 bg-slate-50 border border-slate-200 rounded-lg">
                  <div className="text-slate-500">Confiança / Peso Adaptativo</div>
                  <div className="mt-1 font-mono-tabular font-bold text-slate-900">
                    {activeDiag.confidence_label} · w=
                    {ensemble.adaptive_diagnostics?.[activeDiag.model_id]?.weight?.toFixed(2) ?? '1.00'}
                  </div>
                </div>
              </div>

              <div className="pt-2 space-y-1.5 text-xs">
                {(['P', 'B', 'T'] as const).map((k) => (
                  <div key={k} className="flex items-center justify-between font-mono-tabular">
                    <span className="text-slate-600">Prob. {k}:</span>
                    <span className="font-semibold text-slate-900">
                      {(activeDiag.probabilities[k] * 100).toFixed(2)}%
                    </span>
                  </div>
                ))}
              </div>
            </div>

            <div className="lg:col-span-7 bg-slate-50 border border-slate-200 rounded-lg p-4 text-xs space-y-3 overflow-x-auto">
              {/* Render structured domain diagnostics cleanly */}
              {activeDiag.model_id === 'moving_frequency' && activeDiag.details?.windows && (
                <div>
                  <div className="font-semibold text-slate-800 mb-2">
                    Janelas Móveis (5, 10, 20, 30, 50, 100) vs Histórico Completo
                  </div>
                  <table className="w-full text-left font-mono-tabular">
                    <thead>
                      <tr className="text-slate-500 border-b border-slate-200">
                        <th className="py-1">Janela</th>
                        <th className="py-1 text-right">N</th>
                        <th className="py-1 text-right">P%</th>
                        <th className="py-1 text-right">B%</th>
                        <th className="py-1 text-right">T%</th>
                        <th className="py-1 text-right">z(P)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200/70">
                      {Object.values(activeDiag.details.windows).map((w: any) => (
                        <tr key={w.window}>
                          <td className="py-1">Últimos {w.window}</td>
                          <td className="py-1 text-right">{w.actual_samples}</td>
                          <td className="py-1 text-right">{w.percent.P}%</td>
                          <td className="py-1 text-right">{w.percent.B}%</td>
                          <td className="py-1 text-right">{w.percent.T}%</td>
                          <td className="py-1 text-right">{w.z_scores.P}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {activeDiag.model_id === 'markov_chain' && activeDiag.details?.orders && (
                <div>
                  <div className="font-semibold text-slate-800 mb-2">
                    Cadeias de Markov (Ordens 1, 2 e 3) — Observações de Suporte
                  </div>
                  <div className="space-y-2 font-mono-tabular">
                    {Object.values(activeDiag.details.orders).map((ord: any) => (
                      <div
                        key={ord.order}
                        className="p-2 bg-white border border-slate-200 rounded flex flex-wrap items-center justify-between gap-2"
                      >
                        <span>
                          Ordem {ord.order} ({ord.context ?? '—'}) · {ord.observations} obs.
                        </span>
                        <span>
                          P: {(ord.probabilities.P * 100).toFixed(1)}% · B:{' '}
                          {(ord.probabilities.B * 100).toFixed(1)}% · T:{' '}
                          {(ord.probabilities.T * 100).toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {activeDiag.model_id === 'statistical_tests' && activeDiag.details?.holm_bonferroni && (
                <div>
                  <div className="font-semibold text-slate-800 mb-2">
                    Testes Estatísticos com Correção de Holm-Bonferroni
                  </div>
                  <table className="w-full text-left font-mono-tabular">
                    <thead>
                      <tr className="text-slate-500 border-b border-slate-200">
                        <th className="py-1">Teste</th>
                        <th className="py-1 text-right">p bruto</th>
                        <th className="py-1 text-right">p ajustado (Holm)</th>
                        <th className="py-1 text-right">Significativo</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200/70">
                      {Object.entries(activeDiag.details.holm_bonferroni).map(([name, val]: [string, any]) => (
                        <tr key={name}>
                          <td className="py-1">{name}</td>
                          <td className="py-1 text-right">{val.raw_p}</td>
                          <td className="py-1 text-right">{val.holm_adjusted_p}</td>
                          <td className="py-1 text-right">
                            {val.significant_0_05 ? 'Sim (p<0.05)' : 'Não'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {activeDiag.model_id !== 'moving_frequency' &&
                activeDiag.model_id !== 'markov_chain' &&
                activeDiag.model_id !== 'statistical_tests' && (
                  <div>
                    <div className="font-semibold text-slate-800 mb-2">
                      Parâmetros e Evidência Calculada
                    </div>
                    <pre className="text-[11px] font-mono-tabular text-slate-700 whitespace-pre-wrap break-words max-h-56 overflow-y-auto">
                      {JSON.stringify(activeDiag.details, null, 2)}
                    </pre>
                  </div>
                )}
            </div>
          </div>
        )}
      </div>
    </section>
  );
};
