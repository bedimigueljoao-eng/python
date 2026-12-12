import { useCallback, useEffect, useState } from 'react';
import { AuditHistoryPanel } from './components/AuditHistoryPanel';
import { BacktestingPanel } from './components/BacktestingPanel';
import { BeadRoadPanel } from './components/BeadRoadPanel';
import { HitMissDashboard } from './components/HitMissDashboard';
import { PredictionEnginePanel } from './components/PredictionEnginePanel';
import { StrategiesComparison } from './components/StrategiesComparison';
import {
  correctRound,
  fetchDashboard,
  importScreenshotSample,
  postBulkResults,
  postResult,
  resetEngine,
  runBacktest,
} from './services/api';
import type { BacktestResponse, DashboardResponse, Outcome } from './types/engine';

export default function App() {
  const [dashboard, setDashboard] = useState<DashboardResponse | null>(null);
  const [backtest, setBacktest] = useState<BacktestResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [runningBacktest, setRunningBacktest] = useState(false);
  const [barWindow, setBarWindow] = useState<20 | 50 | 100>(20);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadDashboard = useCallback(async () => {
    try {
      setErrorMsg(null);
      const data = await fetchDashboard(100);
      setDashboard(data);
    } catch (err) {
      setErrorMsg(
        err instanceof Error
          ? err.message
          : 'Não foi possível contactar o motor Python.'
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadDashboard();
  }, [loadDashboard]);

  const handleRegisterOutcome = async (
    outcome: Outcome,
    playerDice?: number,
    bankerDice?: number
  ) => {
    setSubmitting(true);
    setErrorMsg(null);
    try {
      const res = await postResult({
        outcome,
        player_dice: playerDice,
        banker_dice: bankerDice,
      });
      setDashboard(res.dashboard);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Erro ao registar resultado.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleBulkImport = async (sequence: string) => {
    setSubmitting(true);
    setErrorMsg(null);
    try {
      const res = await postBulkResults(sequence);
      setDashboard(res.dashboard);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Erro ao importar sequência.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleImportSample = async () => {
    setSubmitting(true);
    setErrorMsg(null);
    try {
      const res = await importScreenshotSample();
      setDashboard(res.dashboard);
      setBacktest(null);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Erro ao carregar amostra.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleCorrectRound = async (
    position: number,
    newOutcome: Outcome,
    reason: string
  ) => {
    setSubmitting(true);
    setErrorMsg(null);
    try {
      const res = await correctRound(position, newOutcome, reason);
      setDashboard(res.dashboard);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Erro ao corrigir posição.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleRunBacktest = async (warmup: number, maxSteps: number) => {
    setRunningBacktest(true);
    setErrorMsg(null);
    try {
      const res = await runBacktest(warmup, maxSteps);
      setBacktest(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Erro no backtesting.');
    } finally {
      setRunningBacktest(false);
    }
  };

  const handleReset = async () => {
    setSubmitting(true);
    setErrorMsg(null);
    try {
      const res = await resetEngine();
      setDashboard(res.dashboard);
      setBacktest(null);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Erro ao limpar sessão.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleExportAudit = () => {
    if (!dashboard) return;
    const blob = new Blob([JSON.stringify(dashboard, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `bacbo-auditoria-pos-${dashboard.total_rounds}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Strict 3-Zone Top Bar */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur border-b border-slate-200">
        <div className="max-w-[1320px] mx-auto px-6 py-3.5 flex items-center justify-between gap-8">
          <a
            href="#engine"
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            Bac Bo Quant Lab
          </a>

          <nav className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-600">
            <a href="#engine" className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0">
              Previsão
            </a>
            <a href="#performance" className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0">
              Desempenho
            </a>
            <a href="#strategies" className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0">
              Estratégias
            </a>
            <a href="#backtesting" className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0">
              Backtesting
            </a>
            <a href="#audit" className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0">
              Auditoria
            </a>
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              disabled={submitting || !dashboard}
              onClick={() =>
                dashboard && dashboard.total_rounds > 0
                  ? handleExportAudit()
                  : void handleImportSample()
              }
              className="px-4 py-2 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 rounded-lg transition-colors whitespace-nowrap shrink-0 disabled:opacity-50"
            >
              {dashboard && dashboard.total_rounds > 0
                ? 'Exportar Auditoria'
                : 'Carregar Amostra Bac Bo'}
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-[1320px] mx-auto px-6 py-6 space-y-6">
        {errorMsg && (
          <div className="p-4 bg-red-50 border border-red-200 rounded-xl text-sm text-red-800 flex items-center justify-between gap-4">
            <span>{errorMsg}</span>
            <button
              type="button"
              onClick={() => void loadDashboard()}
              className="px-3 py-1 text-xs font-semibold bg-white border border-red-200 rounded-md hover:bg-red-100 whitespace-nowrap shrink-0"
            >
              Tentar novamente
            </button>
          </div>
        )}

        {loading || !dashboard ? (
          <div className="space-y-4">
            <div className="h-44 bg-white border border-slate-200 rounded-xl animate-pulse" />
            <div className="h-64 bg-white border border-slate-200 rounded-xl animate-pulse" />
            <div className="h-64 bg-white border border-slate-200 rounded-xl animate-pulse" />
          </div>
        ) : (
          <>
            <BeadRoadPanel
              rounds={dashboard.rounds}
              totalRounds={dashboard.total_rounds}
              distribution={dashboard.distribution}
              submitting={submitting}
              onRegisterOutcome={handleRegisterOutcome}
              onBulkImport={handleBulkImport}
              onImportScreenshotSample={handleImportSample}
              onReset={handleReset}
            />

            <div id="engine">
              <PredictionEnginePanel
                nextPosition={dashboard.next_position}
                lastRound={dashboard.last_round}
                engine={dashboard.intelligent_prediction_engine}
                totalRounds={dashboard.total_rounds}
              />
            </div>

            <div id="performance">
              <HitMissDashboard
                performance={dashboard.ensemble_performance}
                visualBar={dashboard.visual_history_bar}
                evolution={dashboard.accuracy_evolution}
                strategiesComparison={dashboard.strategies_comparison}
                barWindow={barWindow}
                onChangeBarWindow={setBarWindow}
              />
            </div>

            <div id="strategies">
              <StrategiesComparison
                rows={dashboard.strategies_comparison}
                diagnostics={dashboard.strategy_diagnostics}
                ensemble={dashboard.intelligent_prediction_engine}
              />
            </div>

            <div id="backtesting">
              <BacktestingPanel
                totalRounds={dashboard.total_rounds}
                backtest={backtest}
                running={runningBacktest}
                onRunBacktest={handleRunBacktest}
              />
            </div>

            <div id="audit">
              <AuditHistoryPanel
                predictions={dashboard.audit_predictions}
                revisions={dashboard.audit_revisions}
                rounds={dashboard.rounds}
                submitting={submitting}
                onCorrectRound={handleCorrectRound}
              />
            </div>
          </>
        )}
      </main>
    </div>
  );
}
