import React, { useState } from 'react';
import { AlertTriangle, Check, ChevronDown, ChevronUp, X } from 'lucide-react';
import type { EnsembleState, Outcome, RoundRecord, SuggestedOutcome } from '../types/engine';

interface PredictionEnginePanelProps {
  nextPosition: number;
  lastRound: RoundRecord | null;
  engine: EnsembleState;
  totalRounds: number;
}

const OUTCOME_TEXT: Record<SuggestedOutcome, string> = {
  P: 'JOGADOR (P)',
  B: 'BANCA (B)',
  T: 'EMPATE (T)',
  'SEM SUGESTÃO CONFIÁVEL': 'SEM SUGESTÃO CONFIÁVEL',
};

const SUGGESTION_SURFACE: Record<SuggestedOutcome, string> = {
  P: 'bg-blue-50 border-blue-200 text-blue-900',
  B: 'bg-red-50 border-red-200 text-red-900',
  T: 'bg-amber-50 border-amber-200 text-amber-900',
  'SEM SUGESTÃO CONFIÁVEL': 'bg-slate-100 border-slate-300 text-slate-800',
};

const THEORETICAL: Record<Outcome, number> = {
  P: 44.37,
  B: 44.37,
  T: 11.27,
};

export const PredictionEnginePanel: React.FC<PredictionEnginePanelProps> = ({
  nextPosition,
  lastRound,
  engine,
  totalRounds,
}) => {
  const [showVotes, setShowVotes] = useState(false);
  const probs = engine.probabilities || { P: 0.4437, B: 0.4437, T: 0.1127 };

  const statusTextColor =
    engine.engine_status === 'Ativo'
      ? 'text-emerald-700'
      : engine.engine_status === 'A analisar'
      ? 'text-amber-700'
      : 'text-slate-600';

  return (
    <section className="bg-white border border-slate-200 rounded-xl p-6">
      <div className="flex flex-wrap items-start justify-between gap-4 pb-5 border-b border-slate-100">
        <div>
          <p className="text-xs font-medium text-slate-500">
            Núcleo Multiestratégia & Ensemble Calibrado
          </p>
          <h1 className="mt-1 text-2xl font-bold tracking-tight text-slate-900">
            INTELLIGENT PREDICTION ENGINE
          </h1>
        </div>

        <div className="flex flex-wrap items-center gap-4 text-xs">
          <div>
            <span className="text-slate-500">Próxima Posição: </span>
            <span className="font-mono-tabular font-semibold text-slate-900">#{nextPosition}</span>
          </div>
          <span className="text-slate-300" aria-hidden="true">·</span>
          <div>
            <span className="text-slate-500">Último Resultado: </span>
            <span className="font-mono-tabular font-semibold text-slate-900">
              {lastRound ? `${lastRound.outcome} (#${lastRound.position})` : 'Nenhum'}
            </span>
          </div>
          <span className="text-slate-300" aria-hidden="true">·</span>
          <div>
            <span className="text-slate-500">Estado do Motor: </span>
            <span className={`font-semibold ${statusTextColor}`}>{engine.engine_status}</span>
          </div>
        </div>
      </div>

      {/* Primary Focal Suggestion & Probability Distribution */}
      <div className="mt-6 grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div
          className={`lg:col-span-5 border rounded-xl p-5 flex flex-col justify-between ${
            SUGGESTION_SURFACE[engine.suggestion]
          }`}
        >
          <div>
            <div className="flex items-center justify-between text-xs opacity-80">
              <span>Sugestão Principal (Posição #{nextPosition})</span>
              <span className="font-mono-tabular">
                Confiança: {engine.confidence_label} ({(engine.statistical_confidence * 100).toFixed(0)}%)
              </span>
            </div>
            <div className="mt-3 text-2xl sm:text-3xl font-bold tracking-tight">
              {OUTCOME_TEXT[engine.suggestion]}
            </div>
            <p className="mt-3 text-sm leading-relaxed opacity-90">
              {engine.confidence_justification}
            </p>
          </div>

          {engine.high_divergence && (
            <div className="mt-4 pt-3 border-t border-current/15 flex items-start gap-2 text-xs">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>
                Divergência significativa entre modelos (JSD = {engine.divergence_score.toFixed(3)}).
                Evitar interpretar estimativas como certeza.
              </span>
            </div>
          )}
        </div>

        {/* Category Probabilities vs Theoretical Reference */}
        <div className="lg:col-span-7 flex flex-col justify-between space-y-4">
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-900">
                Probabilidade Estimada por Categoria (vs Referência Teórica)
              </h3>
              <span className="text-xs text-slate-500 font-mono-tabular">
                {totalRounds} rondas analisadas
              </span>
            </div>

            {(['P', 'B', 'T'] as Outcome[]).map((cat) => {
              const estPct = Number(((probs[cat] ?? 0) * 100).toFixed(2));
              const theoPct = THEORETICAL[cat];
              const delta = Number((estPct - theoPct).toFixed(2));
              const barColor =
                cat === 'P' ? 'bg-blue-700' : cat === 'B' ? 'bg-red-600' : 'bg-amber-600';
              const label =
                cat === 'P' ? 'Jogador (P)' : cat === 'B' ? 'Banca (B)' : 'Empate (T)';

              return (
                <div key={cat} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-slate-800">{label}</span>
                    <div className="font-mono-tabular text-slate-700">
                      <span className="font-semibold text-slate-900">{estPct.toFixed(2)}%</span>
                      <span className="text-slate-400 mx-1.5">·</span>
                      <span className="text-slate-500">Teórico: {theoPct.toFixed(2)}%</span>
                      <span
                        className={`ml-2 ${
                          Math.abs(delta) >= 2 ? 'text-slate-800 font-medium' : 'text-slate-400'
                        }`}
                      >
                        ({delta >= 0 ? `+${delta.toFixed(2)}` : delta.toFixed(2)} pp)
                      </span>
                    </div>
                  </div>
                  <div className="h-2.5 w-full bg-slate-100 rounded-full overflow-hidden">
                    <div
                      className={`h-full ${barColor} rounded-full transition-all duration-200`}
                      style={{ width: `${Math.min(100, Math.max(2, estPct))}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          {/* Consensus & Best Validated Model Summary */}
          <div className="pt-4 border-t border-slate-100 grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs">
            <div>
              <div className="text-slate-500">Estratégias Analisadas</div>
              <div className="mt-0.5 text-base font-semibold font-mono-tabular text-slate-900">
                {engine.strategies_analyzed} ({engine.active_strategies_count} ativas)
              </div>
            </div>
            <div>
              <div className="text-slate-500">Concordam</div>
              <div className="mt-0.5 text-base font-semibold font-mono-tabular text-emerald-700">
                {engine.agreeing_count}
              </div>
            </div>
            <div>
              <div className="text-slate-500">Discordam</div>
              <div className="mt-0.5 text-base font-semibold font-mono-tabular text-red-600">
                {engine.disagreeing_count}
              </div>
            </div>
            <div>
              <div className="text-slate-500">Melhor Validado (&ge;20)</div>
              <div className="mt-0.5 text-sm font-semibold text-slate-900 truncate">
                {engine.best_validated_model
                  ? `${engine.best_validated_model.strategy_name} (${engine.best_validated_model.hit_rate}%)`
                  : 'Amostra insuficiente'}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Expandable Strategy Consensus Breakdown */}
      <div className="mt-5 pt-4 border-t border-slate-100">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <p className="text-xs text-slate-500">
            Nota estatística: ferramenta de investigação e análise probabilística. Resultados de dados são eventos aleatórios e não garantem retorno.
          </p>
          <button
            type="button"
            onClick={() => setShowVotes((v) => !v)}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 hover:text-slate-900 whitespace-nowrap shrink-0"
          >
            {showVotes ? 'Ocultar detalhe de concordância' : 'Ver estratégias concordantes e discordantes'}
            {showVotes ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          </button>
        </div>

        {showVotes && (
          <div className="mt-4 grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
            <div className="p-3 bg-slate-50 border border-slate-200 rounded-lg">
              <div className="font-semibold text-emerald-800 mb-2 flex items-center gap-1.5">
                <Check className="w-3.5 h-3.5" />
                Concordam ({engine.agreeing_strategies.length})
              </div>
              {engine.agreeing_strategies.length === 0 ? (
                <p className="text-slate-500">Nenhuma estratégia ativa convergiu.</p>
              ) : (
                <ul className="space-y-1">
                  {engine.agreeing_strategies.map((s) => (
                    <li key={s.model_id} className="flex justify-between text-slate-700">
                      <span>{s.model_name}</span>
                      <span className="font-mono-tabular font-medium">
                        {s.prediction} ({(s.confidence * 100).toFixed(0)}%)
                      </span>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div className="p-3 bg-slate-50 border border-slate-200 rounded-lg">
              <div className="font-semibold text-red-700 mb-2 flex items-center gap-1.5">
                <X className="w-3.5 h-3.5" />
                Discordam ({engine.disagreeing_strategies.length})
              </div>
              {engine.disagreeing_strategies.length === 0 ? (
                <p className="text-slate-500">Sem divergência entre estratégias ativas.</p>
              ) : (
                <ul className="space-y-1">
                  {engine.disagreeing_strategies.map((s) => (
                    <li key={s.model_id} className="flex justify-between text-slate-700">
                      <span>{s.model_name}</span>
                      <span className="font-mono-tabular font-medium">
                        {s.prediction} ({(s.confidence * 100).toFixed(0)}%)
                      </span>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div className="p-3 bg-slate-50 border border-slate-200 rounded-lg">
              <div className="font-semibold text-slate-700 mb-2">
                Sem Evidência Suficiente ({engine.insufficient_models.length})
              </div>
              {engine.insufficient_models.length === 0 ? (
                <p className="text-slate-500">Todos os modelos atingiram o mínimo de amostra.</p>
              ) : (
                <ul className="space-y-1 text-slate-600">
                  {engine.insufficient_models.map((name) => (
                    <li key={name}>{name}</li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        )}
      </div>
    </section>
  );
};
