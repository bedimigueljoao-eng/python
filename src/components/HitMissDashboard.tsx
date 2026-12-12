import React, { useEffect, useState } from 'react';
import { Check, Clock, X } from 'lucide-react';
import type {
  EvolutionPoint,
  StrategyPerformance,
  VisualBarBlock,
} from '../types/engine';

interface HitMissDashboardProps {
  performance: StrategyPerformance;
  visualBar: VisualBarBlock[];
  evolution: EvolutionPoint[];
  strategiesComparison: StrategyPerformance[];
  barWindow: 20 | 50 | 100;
  onChangeBarWindow: (w: 20 | 50 | 100) => void;
}

export const HitMissDashboard: React.FC<HitMissDashboardProps> = ({
  performance,
  visualBar,
  evolution,
  strategiesComparison,
  barWindow,
  onChangeBarWindow,
}) => {
  const visibleBlocks = visualBar.slice(-barWindow);
  const [selectedBlock, setSelectedBlock] = useState<VisualBarBlock | null>(null);

  useEffect(() => {
    if (visibleBlocks.length > 0) {
      setSelectedBlock(visibleBlocks[visibleBlocks.length - 1]);
    } else {
      setSelectedBlock(null);
    }
  }, [visualBar.length, barWindow]);

  // SVG dimensions for Hit Rate Evolution Chart
  const chartW = 540;
  const chartH = 180;
  const padL = 38;
  const padR = 14;
  const padT = 14;
  const padB = 26;
  const innerW = chartW - padL - padR;
  const innerH = chartH - padT - padB;

  const toX = (idx: number, total: number) =>
    total <= 1 ? padL : padL + (idx / (total - 1)) * innerW;
  const toY = (pct: number) => padT + innerH - (Math.min(100, Math.max(0, pct)) / 100) * innerH;

  const cumPath =
    evolution.length > 0
      ? evolution
          .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${toX(i, evolution.length).toFixed(1)} ${toY(pt.cumulative_hit_rate).toFixed(1)}`)
          .join(' ')
      : '';

  const rollPath =
    evolution.length > 0
      ? evolution
          .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${toX(i, evolution.length).toFixed(1)} ${toY(pt.rolling_20_hit_rate).toFixed(1)}`)
          .join(' ')
      : '';

  const refY = toY(44.37);

  // Strategy performance chart items (exclude strategies with 0 evaluated if others exist)
  const chartStrats = strategiesComparison.slice(0, 8);

  return (
    <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-100">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Contador Permanente e Barra Visual de Acertos e Erros
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Taxa de acerto = (Acertos / Previsões Avaliadas) × 100 · Previsões pendentes excluídas do cálculo
          </p>
        </div>

        <div className="flex items-center gap-2 text-xs font-mono-tabular">
          {performance.current_consecutive_hits > 0 && (
            <span className="font-semibold text-emerald-700">
              Sequência atual: {performance.current_consecutive_hits} acerto(s) consecutivo(s)
            </span>
          )}
          {performance.current_consecutive_misses > 0 && (
            <span className="font-semibold text-red-600">
              Sequência atual: {performance.current_consecutive_misses} erro(s) consecutivo(s)
            </span>
          )}
          {performance.current_consecutive_hits === 0 && performance.current_consecutive_misses === 0 && (
            <span className="text-slate-500">Sem sequência ativa avaliada</span>
          )}
        </div>
      </div>

      {/* KPI Metrics Grid */}
      <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-4">
        <div className="p-3 bg-slate-50 border border-slate-200 rounded-lg">
          <div className="text-xs text-slate-500">Total Previsões</div>
          <div className="mt-1 text-xl font-bold font-mono-tabular text-slate-900">
            {performance.total_predictions}
          </div>
        </div>
        <div className="p-3 bg-slate-50 border border-slate-200 rounded-lg">
          <div className="text-xs text-slate-500">Avaliadas</div>
          <div className="mt-1 text-xl font-bold font-mono-tabular text-slate-900">
            {performance.evaluated_predictions}
          </div>
        </div>
        <div className="p-3 bg-emerald-50 border border-emerald-200 rounded-lg">
          <div className="text-xs text-emerald-800">Acertos</div>
          <div className="mt-1 text-xl font-bold font-mono-tabular text-emerald-700">
            {performance.hits}
          </div>
        </div>
        <div className="p-3 bg-red-50 border border-red-200 rounded-lg">
          <div className="text-xs text-red-800">Erros</div>
          <div className="mt-1 text-xl font-bold font-mono-tabular text-red-600">
            {performance.misses}
          </div>
        </div>
        <div className="p-3 bg-slate-50 border border-slate-200 rounded-lg">
          <div className="text-xs text-slate-500">Taxa de Acerto</div>
          <div className="mt-1 text-xl font-bold font-mono-tabular text-slate-900">
            {performance.hit_rate.toFixed(1)}%
          </div>
        </div>
        <div className="p-3 bg-slate-50 border border-slate-200 rounded-lg">
          <div className="text-xs text-slate-500">Taxa de Erro</div>
          <div className="mt-1 text-xl font-bold font-mono-tabular text-slate-700">
            {performance.miss_rate.toFixed(1)}%
          </div>
        </div>
        <div className="p-3 bg-slate-50 border border-slate-200 rounded-lg">
          <div className="text-xs text-slate-500">Pendentes</div>
          <div className="mt-1 text-xl font-bold font-mono-tabular text-slate-600">
            {performance.pending_predictions}
          </div>
        </div>
        <div className="p-3 bg-slate-50 border border-slate-200 rounded-lg">
          <div className="text-xs text-slate-500">Melhor / Pior Seq.</div>
          <div className="mt-1 text-base font-bold font-mono-tabular text-slate-900">
            <span className="text-emerald-700">{performance.best_hit_streak}✓</span>
            <span className="text-slate-400 mx-1">/</span>
            <span className="text-red-600">{performance.worst_miss_streak}✕</span>
          </div>
        </div>
      </div>

      {/* Rolling 10 / 20 / 50 / 100 Performance */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        {(['last_10', 'last_20', 'last_50', 'last_100'] as const).map((key) => {
          const w = performance.rolling[key];
          return (
            <div
              key={key}
              className="px-3.5 py-2.5 border border-slate-200 rounded-lg flex items-center justify-between text-xs"
            >
              <div>
                <div className="font-medium text-slate-700">Últimas {w.window}</div>
                <div className="text-slate-400 font-mono-tabular">
                  {w.hits}✓ / {w.misses}✕ ({w.evaluated} aval.)
                </div>
              </div>
              <div className="text-base font-bold font-mono-tabular text-slate-900">
                {w.evaluated > 0 ? `${w.hit_rate.toFixed(1)}%` : '—'}
              </div>
            </div>
          );
        })}
      </div>

      {/* MANDATORY HORIZONTAL VISUAL SEQUENCE BAR */}
      <div className="pt-2 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3 text-xs">
            <span className="font-semibold text-slate-900">
              Barra Visual das Últimas Previsões
            </span>
            <span className="text-slate-400">·</span>
            <span className="inline-flex items-center gap-1 text-emerald-700 font-medium">
              <Check className="w-3.5 h-3.5" /> Correta
            </span>
            <span className="inline-flex items-center gap-1 text-red-600 font-medium">
              <X className="w-3.5 h-3.5" /> Incorreta
            </span>
            <span className="inline-flex items-center gap-1 text-slate-500 font-medium">
              <Clock className="w-3.5 h-3.5" /> Pendente
            </span>
          </div>

          <div className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
            {([20, 50, 100] as const).map((w) => (
              <button
                key={w}
                type="button"
                onClick={() => onChangeBarWindow(w)}
                className={`px-3 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  barWindow === w
                    ? 'bg-white text-slate-900 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Últimas {w}
              </button>
            ))}
          </div>
        </div>

        {visibleBlocks.length === 0 ? (
          <div className="p-6 text-center bg-slate-50 border border-slate-200 rounded-lg text-sm text-slate-500">
            Ainda não existem previsões registadas. Introduza resultados acima ou importe a amostra Bac Bo para gerar a sequência visual.
          </div>
        ) : (
          <>
            <div className="flex flex-wrap items-center gap-1.5 p-3 bg-slate-50 border border-slate-200 rounded-lg">
              {visibleBlocks.map((block) => {
                const isSelected = selectedBlock?.id === block.id;
                const style =
                  block.status === 'HIT'
                    ? 'bg-emerald-600 text-white border-emerald-700 hover:bg-emerald-700'
                    : block.status === 'MISS'
                    ? 'bg-red-600 text-white border-red-700 hover:bg-red-700'
                    : 'bg-slate-300 text-slate-800 border-slate-400 hover:bg-slate-400';

                return (
                  <button
                    key={block.id}
                    type="button"
                    onClick={() => setSelectedBlock(block)}
                    onMouseEnter={() => setSelectedBlock(block)}
                    title={`Posição #${block.position}: Sugerido ${block.suggested_outcome} | Real ${block.actual_outcome ?? 'Pendente'}`}
                    className={`w-8 h-8 rounded-md border flex items-center justify-center text-xs font-bold font-mono-tabular transition-transform ${style} ${
                      isSelected ? 'ring-2 ring-slate-900 ring-offset-1 scale-105' : ''
                    }`}
                  >
                    {block.status === 'HIT' ? '✓' : block.status === 'MISS' ? '✕' : '•'}
                  </button>
                );
              })}
            </div>

            {selectedBlock && (
              <div className="px-4 py-3 bg-slate-50 border border-slate-200 rounded-lg grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 text-xs">
                <div>
                  <div className="text-slate-500">Posição da Previsão</div>
                  <div className="font-mono-tabular font-semibold text-slate-900">
                    #{selectedBlock.position}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Resultado Sugerido</div>
                  <div className="font-mono-tabular font-semibold text-slate-900">
                    {selectedBlock.suggested_outcome}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Resultado Real</div>
                  <div className="font-mono-tabular font-semibold text-slate-900">
                    {selectedBlock.actual_outcome ?? 'Pendente'}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Estratégia Utilizada</div>
                  <div className="font-medium text-slate-900 truncate">
                    {selectedBlock.strategy_name}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Prob. Estimada</div>
                  <div className="font-mono-tabular font-semibold text-slate-900">
                    {selectedBlock.estimated_probability.toFixed(1)}%
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Data e Hora</div>
                  <div className="font-mono-tabular text-slate-700 truncate">
                    {new Date(selectedBlock.created_at).toLocaleString('pt-PT')}
                  </div>
                </div>
              </div>
            )}
          </>
        )}
      </div>

      {/* Charts: Accuracy Evolution + Per-Strategy Performance */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 pt-2">
        <div className="border border-slate-200 rounded-lg p-4">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-slate-900">
              Evolução da Taxa de Acerto (Ensemble)
            </h3>
            <div className="flex items-center gap-3 text-[11px] text-slate-600">
              <span className="inline-flex items-center gap-1">
                <span className="w-3 h-0.5 bg-blue-700 inline-block" /> Acumulada
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="w-3 h-0.5 bg-emerald-600 inline-block" /> Móvel (20)
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="w-3 h-0.5 border-t border-dashed border-slate-400 inline-block" /> 44.4% Ref.
              </span>
            </div>
          </div>

          {evolution.length < 2 ? (
            <div className="h-[180px] flex items-center justify-center text-xs text-slate-400">
              São necessárias pelo menos 2 previsões avaliadas para traçar a curva evolutiva.
            </div>
          ) : (
            <svg viewBox={`0 0 ${chartW} ${chartH}`} className="w-full h-auto">
              {[0, 25, 50, 75, 100].map((tick) => {
                const y = toY(tick);
                return (
                  <g key={tick}>
                    <line
                      x1={padL}
                      x2={chartW - padR}
                      y1={y}
                      y2={y}
                      stroke="#e2e8f0"
                      strokeWidth="1"
                    />
                    <text
                      x={padL - 6}
                      y={y + 3}
                      textAnchor="end"
                      className="fill-slate-400 text-[10px] font-mono-tabular"
                    >
                      {tick}%
                    </text>
                  </g>
                );
              })}

              {/* 44.37% theoretical Bac Bo P/B reference line */}
              <line
                x1={padL}
                x2={chartW - padR}
                y1={refY}
                y2={refY}
                stroke="#94a3b8"
                strokeDasharray="4 3"
                strokeWidth="1"
              />

              <path d={rollPath} fill="none" stroke="#16a34a" strokeWidth="1.75" />
              <path d={cumPath} fill="none" stroke="#1d4ed8" strokeWidth="2.25" />
            </svg>
          )}
        </div>

        <div className="border border-slate-200 rounded-lg p-4">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-slate-900">
              Desempenho por Estratégia (Taxa de Acerto Avaliada)
            </h3>
            <span className="text-[11px] text-slate-500">Top 8 modelos</span>
          </div>

          <div className="space-y-2.5">
            {chartStrats.map((st) => (
              <div key={st.strategy_id} className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-700 truncate pr-2">
                    {st.strategy_name}
                  </span>
                  <span className="font-mono-tabular text-slate-800 shrink-0">
                    {st.evaluated_predictions > 0
                      ? `${st.hit_rate.toFixed(1)}% (${st.hits}/${st.evaluated_predictions})`
                      : 'Sem avaliações'}
                  </span>
                </div>
                <div className="h-2 w-full bg-slate-100 rounded-full overflow-hidden">
                  <div
                    className={`h-full rounded-full ${
                      st.strategy_id === 'ensemble'
                        ? 'bg-slate-900'
                        : st.sample_sufficient
                        ? 'bg-blue-700'
                        : 'bg-slate-400'
                    }`}
                    style={{ width: `${Math.min(100, Math.max(0, st.hit_rate))}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
};
