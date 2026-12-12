import React, { useState } from 'react';
import { Edit3, ShieldCheck } from 'lucide-react';
import type {
  AuditPredictionRecord,
  AuditRevision,
  Outcome,
  RoundRecord,
} from '../types/engine';

interface AuditHistoryPanelProps {
  predictions: AuditPredictionRecord[];
  revisions: AuditRevision[];
  rounds: RoundRecord[];
  submitting: boolean;
  onCorrectRound: (position: number, newOutcome: Outcome, reason: string) => Promise<void>;
}

export const AuditHistoryPanel: React.FC<AuditHistoryPanelProps> = ({
  predictions,
  revisions,
  rounds,
  submitting,
  onCorrectRound,
}) => {
  const [viewMode, setViewMode] = useState<'predictions' | 'rounds' | 'revisions' | 'android'>(
    'predictions'
  );
  const [editingRound, setEditingRound] = useState<RoundRecord | null>(null);
  const [newOutcome, setNewOutcome] = useState<Outcome>('P');
  const [reason, setReason] = useState('');

  const handleSaveCorrection = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!editingRound) return;
    await onCorrectRound(editingRound.position, newOutcome, reason || 'Correção de histórico');
    setEditingRound(null);
    setReason('');
  };

  return (
    <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-100">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Histórico Imutável, Auditoria e Integração Android
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Todas as previsões permanecem registadas de forma imutável. Correções preservam o registo original em log de revisões.
          </p>
        </div>

        <div className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
          {(
            [
              ['predictions', `Previsões (${predictions.length})`],
              ['rounds', `Rondas (${rounds.length})`],
              ['revisions', `Revisões (${revisions.length})`],
              ['android', 'API Android'],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => setViewMode(id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                viewMode === id
                  ? 'bg-white text-slate-900 shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {editingRound && (
        <form
          onSubmit={handleSaveCorrection}
          className="p-4 bg-slate-50 border border-slate-200 rounded-lg space-y-3"
        >
          <div className="text-xs font-semibold text-slate-900">
            Corrigir Posição #{editingRound.position} (Atual: {editingRound.outcome})
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
            <div>
              <label className="block text-slate-600 mb-1">Novo Resultado</label>
              <select
                value={newOutcome}
                onChange={(e) => setNewOutcome(e.target.value as Outcome)}
                className="w-full px-3 py-1.5 bg-white border border-slate-300 rounded-md font-mono-tabular"
              >
                <option value="P">Jogador (P)</option>
                <option value="B">Banca (B)</option>
                <option value="T">Empate (T)</option>
              </select>
            </div>
            <div className="sm:col-span-2">
              <label className="block text-slate-600 mb-1">Motivo da Correção (obrigatório para auditoria)</label>
              <input
                type="text"
                required
                value={reason}
                onChange={(e) => setReason(e.target.value)}
                placeholder="Ex: Erro de leitura na mesa Bac Bo"
                className="w-full px-3 py-1.5 bg-white border border-slate-300 rounded-md"
              />
            </div>
          </div>
          <div className="flex justify-end gap-2">
            <button
              type="button"
              onClick={() => setEditingRound(null)}
              className="px-3 py-1.5 text-xs font-medium text-slate-600 hover:text-slate-900"
            >
              Cancelar
            </button>
            <button
              type="submit"
              disabled={submitting || newOutcome === editingRound.outcome}
              className="px-4 py-1.5 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 rounded-md disabled:opacity-40"
            >
              Confirmar e Reavaliar Auditavelmente
            </button>
          </div>
        </form>
      )}

      {viewMode === 'predictions' && (
        <div className="overflow-x-auto max-h-96 overflow-y-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead className="sticky top-0 bg-white border-b border-slate-200 text-slate-500">
              <tr>
                <th className="py-2 pr-3 font-medium">Pos.</th>
                <th className="py-2 px-2 font-medium">ID / Versão</th>
                <th className="py-2 px-2 font-medium">Estratégia</th>
                <th className="py-2 px-2 font-medium text-right">P / B / T</th>
                <th className="py-2 px-2 font-medium">Sugestão</th>
                <th className="py-2 px-2 font-medium">Real</th>
                <th className="py-2 px-2 font-medium">Estado</th>
                <th className="py-2 pl-2 font-medium text-right">Data</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono-tabular">
              {predictions.map((p) => (
                <tr
                  key={p.id}
                  className={p.superseded_by_revision ? 'opacity-50 bg-slate-50' : 'hover:bg-slate-50'}
                >
                  <td className="py-2 pr-3 font-semibold text-slate-900">#{p.position}</td>
                  <td className="py-2 px-2 text-slate-500">
                    {p.id.slice(0, 8)} · {p.model_version}
                  </td>
                  <td className="py-2 px-2 font-sans text-slate-800">{p.strategy_name}</td>
                  <td className="py-2 px-2 text-right text-slate-600">
                    {(p.prob_p * 100).toFixed(0)}% / {(p.prob_b * 100).toFixed(0)}% / {(p.prob_t * 100).toFixed(0)}%
                  </td>
                  <td className="py-2 px-2 font-semibold text-slate-900">{p.suggested_outcome}</td>
                  <td className="py-2 px-2 text-slate-800">{p.actual_outcome ?? '—'}</td>
                  <td className="py-2 px-2">
                    <span
                      className={
                        p.evaluation_status === 'HIT'
                          ? 'text-emerald-700 font-semibold'
                          : p.evaluation_status === 'MISS'
                          ? 'text-red-600 font-semibold'
                          : 'text-slate-500'
                      }
                    >
                      {p.evaluation_status}
                      {p.superseded_by_revision ? ' (Substituída)' : ''}
                    </span>
                  </td>
                  <td className="py-2 pl-2 text-right text-slate-500">
                    {new Date(p.created_at).toLocaleTimeString('pt-PT')}
                  </td>
                </tr>
              ))}
              {predictions.length === 0 && (
                <tr>
                  <td colSpan={8} className="py-6 text-center text-slate-400 font-sans">
                    Nenhuma previsão registada até ao momento.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      )}

      {viewMode === 'rounds' && (
        <div className="overflow-x-auto max-h-96 overflow-y-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead className="sticky top-0 bg-white border-b border-slate-200 text-slate-500">
              <tr>
                <th className="py-2 pr-3 font-medium">Posição</th>
                <th className="py-2 px-3 font-medium">Resultado</th>
                <th className="py-2 px-3 font-medium">Dados (P / B)</th>
                <th className="py-2 px-3 font-medium">Origem</th>
                <th className="py-2 px-3 font-medium">Registado em</th>
                <th className="py-2 pl-3 font-medium text-right">Ação</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono-tabular">
              {[...rounds].reverse().map((r) => (
                <tr key={r.position} className="hover:bg-slate-50">
                  <td className="py-2 pr-3 font-semibold text-slate-900">#{r.position}</td>
                  <td className="py-2 px-3 font-semibold text-slate-900">
                    {r.outcome} {r.is_corrected ? '(Corrigido)' : ''}
                  </td>
                  <td className="py-2 px-3 text-slate-600">
                    {r.player_dice ?? '—'} / {r.banker_dice ?? '—'}
                  </td>
                  <td className="py-2 px-3 font-sans text-slate-600">{r.source}</td>
                  <td className="py-2 px-3 text-slate-500">
                    {new Date(r.created_at).toLocaleString('pt-PT')}
                  </td>
                  <td className="py-2 pl-3 text-right font-sans">
                    <button
                      type="button"
                      onClick={() => {
                        setEditingRound(r);
                        setNewOutcome(r.outcome);
                      }}
                      className="inline-flex items-center gap-1 text-slate-600 hover:text-slate-900"
                    >
                      <Edit3 className="w-3.5 h-3.5" /> Corrigir
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {viewMode === 'revisions' && (
        <div className="space-y-2 text-xs">
          {revisions.length === 0 ? (
            <p className="py-4 text-center text-slate-400">
              Nenhuma correção histórica efetuada.
            </p>
          ) : (
            revisions.map((rev) => (
              <div
                key={rev.revision_id}
                className="p-3 bg-slate-50 border border-slate-200 rounded-lg flex flex-wrap items-center justify-between gap-2"
              >
                <div>
                  <span className="font-mono-tabular font-semibold text-slate-900">
                    Posição #{rev.position}: {rev.old_outcome} → {rev.new_outcome}
                  </span>
                  <span className="text-slate-400 mx-2">·</span>
                  <span className="text-slate-700">{rev.reason}</span>
                </div>
                <div className="font-mono-tabular text-slate-500">
                  {rev.prior_records_count} registos preservados ·{' '}
                  {new Date(rev.created_at).toLocaleString('pt-PT')}
                </div>
              </div>
            ))
          )}
        </div>
      )}

      {viewMode === 'android' && (
        <div className="p-4 bg-slate-50 border border-slate-200 rounded-lg text-xs space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-slate-200">
            <div>
              <div className="font-semibold text-slate-900">
                Motor Python Autónomo (1 ficheiro, zero dependências externas)
              </div>
              <p className="text-slate-600 mt-0.5">
                Corre diretamente no Python já instalado no seu computador sem precisar de pip install.
              </p>
            </div>
            <a
              href="/api/download/standalone-python"
              download="bacbo_motor.py"
              className="px-3.5 py-2 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 rounded-lg transition-colors whitespace-nowrap shrink-0"
            >
              Descarregar bacbo_motor.py
            </a>
          </div>

          <div className="flex items-center gap-2 font-semibold text-slate-900">
            <ShieldCheck className="w-4 h-4 text-emerald-700" />
            Arquitetura Segura de Comunicação Android ↔ Motor Python (FastAPI)
          </div>
          <p className="text-slate-600 leading-relaxed">
            A aplicação Android comunica exclusivamente por HTTPS com os endpoints REST abaixo. Nenhuma chave de API, segredo ou credencial é embutida no código cliente Android.
          </p>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-2 font-mono-tabular text-[11px]">
            <div className="p-2.5 bg-white border border-slate-200 rounded">
              <div className="font-semibold text-slate-900">POST /api/results</div>
              <div className="text-slate-500 mt-0.5">
                {`{ "outcome": "P", "player_dice": 9, "banker_dice": 4 }`}
              </div>
            </div>
            <div className="p-2.5 bg-white border border-slate-200 rounded">
              <div className="font-semibold text-slate-900">GET /api/dashboard?bar_limit=20</div>
              <div className="text-slate-500 mt-0.5">
                Retorna previsão atual, barra visual e métricas
              </div>
            </div>
            <div className="p-2.5 bg-white border border-slate-200 rounded">
              <div className="font-semibold text-slate-900">POST /api/backtest</div>
              <div className="text-slate-500 mt-0.5">
                {`{ "warmup": 25, "max_steps": 120 }`}
              </div>
            </div>
            <div className="p-2.5 bg-white border border-slate-200 rounded">
              <div className="font-semibold text-slate-900">GET /api/predictions</div>
              <div className="text-slate-500 mt-0.5">
                Consulta o histórico imutável de auditoria
              </div>
            </div>
          </div>
        </div>
      )}
    </section>
  );
};
