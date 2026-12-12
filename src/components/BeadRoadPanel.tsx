import React, { useState } from 'react';
import { Download, RotateCcw, Upload } from 'lucide-react';
import type { Outcome, RoundRecord } from '../types/engine';

interface BeadRoadPanelProps {
  rounds: RoundRecord[];
  totalRounds: number;
  distribution: {
    counts: Record<Outcome, number>;
    percent: Record<Outcome, number>;
    theoretical_percent: Record<Outcome, number>;
  };
  submitting: boolean;
  onRegisterOutcome: (outcome: Outcome, playerDice?: number, bankerDice?: number) => Promise<void>;
  onBulkImport: (seq: string) => Promise<void>;
  onImportScreenshotSample: () => Promise<void>;
  onReset: () => Promise<void>;
}

const OUTCOME_DISC_STYLES: Record<Outcome, string> = {
  P: 'bg-blue-700 text-white border-blue-800',
  B: 'bg-red-600 text-white border-red-700',
  T: 'bg-amber-600 text-white border-amber-700',
};

export const BeadRoadPanel: React.FC<BeadRoadPanelProps> = ({
  rounds,
  totalRounds,
  distribution,
  submitting,
  onRegisterOutcome,
  onBulkImport,
  onImportScreenshotSample,
  onReset,
}) => {
  const [showBulkModal, setShowBulkModal] = useState(false);
  const [bulkInput, setBulkInput] = useState('');
  const [playerDice, setPlayerDice] = useState<string>('');
  const [bankerDice, setBankerDice] = useState<string>('');
  const [confirmReset, setConfirmReset] = useState(false);

  // Arrange latest rounds into 6-row columns (standard Bac Bo Bead Road)
  const displayRounds = rounds.slice(-144);
  const numCols = Math.max(18, Math.ceil(displayRounds.length / 6));
  const columns: Array<Array<RoundRecord | null>> = [];
  for (let c = 0; c < numCols; c++) {
    const col: Array<RoundRecord | null> = [];
    for (let r = 0; r < 6; r++) {
      const idx = c * 6 + r;
      col.push(displayRounds[idx] ?? null);
    }
    columns.push(col);
  }

  const handleQuickAdd = async (outcome: Outcome) => {
    const pDice = playerDice ? Number(playerDice) : undefined;
    const bDice = bankerDice ? Number(bankerDice) : undefined;
    await onRegisterOutcome(outcome, pDice, bDice);
    setPlayerDice('');
    setBankerDice('');
  };

  const handleBulkSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!bulkInput.trim()) return;
    await onBulkImport(bulkInput);
    setBulkInput('');
    setShowBulkModal(false);
  };

  return (
    <section className="bg-white border border-slate-200 rounded-xl p-6">
      <div className="flex flex-wrap items-center justify-between gap-4 pb-5 border-b border-slate-100">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Registo em Tempo Real e Mapa Bac Bo (Bead Road)
          </h2>
          <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-500">
            <span className="font-mono-tabular">{totalRounds} rondas registadas</span>
            <span aria-hidden="true">·</span>
            <span className="font-mono-tabular text-blue-700 font-medium">
              Jogador (P): {distribution.counts.P} ({distribution.percent.P}%)
            </span>
            <span aria-hidden="true">·</span>
            <span className="font-mono-tabular text-red-600 font-medium">
              Banca (B): {distribution.counts.B} ({distribution.percent.B}%)
            </span>
            <span aria-hidden="true">·</span>
            <span className="font-mono-tabular text-amber-700 font-medium">
              Empate (T): {distribution.counts.T} ({distribution.percent.T}%)
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={submitting}
            onClick={() => onImportScreenshotSample()}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-lg transition-colors whitespace-nowrap shrink-0 disabled:opacity-50"
          >
            <Download className="w-3.5 h-3.5" />
            Importar Amostra Bac Bo (Captura)
          </button>
          <button
            type="button"
            disabled={submitting}
            onClick={() => setShowBulkModal((v) => !v)}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-lg transition-colors whitespace-nowrap shrink-0 disabled:opacity-50"
          >
            <Upload className="w-3.5 h-3.5" />
            Importar Sequência
          </button>
          {confirmReset ? (
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={submitting}
                onClick={async () => {
                  await onReset();
                  setConfirmReset(false);
                }}
                className="px-3 py-2 text-xs font-semibold text-white bg-red-600 hover:bg-red-700 rounded-lg transition-colors whitespace-nowrap shrink-0"
              >
                Confirmar Limpeza
              </button>
              <button
                type="button"
                onClick={() => setConfirmReset(false)}
                className="px-2.5 py-2 text-xs font-medium text-slate-600 hover:text-slate-900 whitespace-nowrap shrink-0"
              >
                Cancelar
              </button>
            </div>
          ) : (
            <button
              type="button"
              disabled={submitting || totalRounds === 0}
              onClick={() => setConfirmReset(true)}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-600 hover:text-red-600 hover:bg-red-50 rounded-lg transition-colors whitespace-nowrap shrink-0 disabled:opacity-40"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Limpar Sessão
            </button>
          )}
        </div>
      </div>

      {showBulkModal && (
        <form
          onSubmit={handleBulkSubmit}
          className="mt-4 p-4 bg-slate-50 border border-slate-200 rounded-lg space-y-3"
        >
          <label className="block text-xs font-medium text-slate-700">
            Cole uma sequência de resultados (ex: <span className="font-mono-tabular">P, P, B, T, B</span> ou <span className="font-mono-tabular">PPBTBP</span>)
          </label>
          <textarea
            rows={2}
            value={bulkInput}
            onChange={(e) => setBulkInput(e.target.value)}
            placeholder="P P B T B P B P P..."
            className="w-full px-3 py-2 text-sm font-mono-tabular bg-white border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-slate-900"
          />
          <div className="flex items-center justify-end gap-2">
            <button
              type="button"
              onClick={() => setShowBulkModal(false)}
              className="px-3 py-1.5 text-xs font-medium text-slate-600 hover:text-slate-900"
            >
              Cancelar
            </button>
            <button
              type="submit"
              disabled={submitting || !bulkInput.trim()}
              className="px-4 py-1.5 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 rounded-lg disabled:opacity-50"
            >
              {submitting ? 'A processar sequência...' : 'Processar e Avaliar Sequencialmente'}
            </button>
          </div>
        </form>
      )}

      {/* Action Strip for Live Input + Bead Road Matrix */}
      <div className="mt-5 grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-4 space-y-4">
          <div>
            <p className="text-xs font-medium text-slate-600 mb-2">
              Introduzir próximo resultado real (atualiza todo o motor automaticamente)
            </p>
            <div className="grid grid-cols-3 gap-2">
              <button
                type="button"
                disabled={submitting}
                onClick={() => handleQuickAdd('P')}
                className="min-h-[44px] px-3 py-2.5 rounded-lg bg-blue-700 hover:bg-blue-800 text-white text-sm font-semibold transition-colors whitespace-nowrap disabled:opacity-50"
              >
                Jogador (P)
              </button>
              <button
                type="button"
                disabled={submitting}
                onClick={() => handleQuickAdd('B')}
                className="min-h-[44px] px-3 py-2.5 rounded-lg bg-red-600 hover:bg-red-700 text-white text-sm font-semibold transition-colors whitespace-nowrap disabled:opacity-50"
              >
                Banca (B)
              </button>
              <button
                type="button"
                disabled={submitting}
                onClick={() => handleQuickAdd('T')}
                className="min-h-[44px] px-3 py-2.5 rounded-lg bg-amber-600 hover:bg-amber-700 text-white text-sm font-semibold transition-colors whitespace-nowrap disabled:opacity-50"
              >
                Empate (T)
              </button>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs text-slate-500 mb-1">
                Soma Dados Jogador (opc.)
              </label>
              <input
                type="number"
                min={2}
                max={12}
                value={playerDice}
                onChange={(e) => setPlayerDice(e.target.value)}
                placeholder="2–12"
                className="w-full px-3 py-1.5 text-sm font-mono-tabular bg-slate-50 border border-slate-200 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-600"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-500 mb-1">
                Soma Dados Banca (opc.)
              </label>
              <input
                type="number"
                min={2}
                max={12}
                value={bankerDice}
                onChange={(e) => setBankerDice(e.target.value)}
                placeholder="2–12"
                className="w-full px-3 py-1.5 text-sm font-mono-tabular bg-slate-50 border border-slate-200 rounded-lg focus:outline-none focus:ring-2 focus:ring-red-600"
              />
            </div>
          </div>
        </div>

        <div className="lg:col-span-8">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-medium text-slate-600">
              Mapa Bead Road (últimas {displayRounds.length} rondas)
            </span>
            <span className="text-xs text-slate-400 font-mono-tabular">
              Ref. Teórica Bac Bo: P 44.37% · B 44.37% · T 11.27%
            </span>
          </div>
          <div className="overflow-x-auto pb-1">
            <div className="inline-grid grid-flow-col gap-1 p-2.5 bg-slate-50 border border-slate-200 rounded-lg">
              {columns.map((col, colIdx) => (
                <div key={colIdx} className="grid grid-rows-6 gap-1">
                  {col.map((cell, rowIdx) => (
                    <div
                      key={rowIdx}
                      title={
                        cell
                          ? `Posição #${cell.position}: ${cell.outcome}${cell.is_corrected ? ' (Corrigido)' : ''}`
                          : 'Vazio'
                      }
                      className={`w-6 h-6 rounded-full flex items-center justify-center text-[11px] font-bold font-mono-tabular border ${
                        cell
                          ? OUTCOME_DISC_STYLES[cell.outcome]
                          : 'bg-white border-slate-200 text-transparent'
                      }`}
                    >
                      {cell ? cell.outcome : '.'}
                    </div>
                  ))}
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
