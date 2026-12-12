export type Outcome = 'P' | 'B' | 'T';
export type SuggestedOutcome = Outcome | 'SEM SUGESTÃO CONFIÁVEL';

export interface RoundRecord {
  position: number;
  outcome: Outcome;
  player_dice: number | null;
  banker_dice: number | null;
  source: string;
  created_at: string;
  updated_at?: string | null;
  is_corrected: number;
}

export interface StrategyVoteItem {
  model_id: string;
  model_name: string;
  prediction: SuggestedOutcome;
  confidence: number;
}

export interface BestValidatedModel {
  strategy_id: string;
  strategy_name: string;
  hit_rate: number;
  log_loss: number | null;
  brier_score: number | null;
  evaluated_predictions: number;
}

export interface EnsembleState {
  engine_status: 'Ativo' | 'A analisar' | 'Sem dados suficientes';
  suggestion: SuggestedOutcome;
  probabilities: Record<Outcome, number>;
  statistical_confidence: number;
  confidence_label: string;
  confidence_justification: string;
  strategies_analyzed: number;
  active_strategies_count: number;
  agreeing_strategies: StrategyVoteItem[];
  disagreeing_strategies: StrategyVoteItem[];
  agreeing_count: number;
  disagreeing_count: number;
  divergence_score: number;
  high_divergence: boolean;
  best_validated_model: BestValidatedModel | null;
  insufficient_models: string[];
  adaptive_diagnostics: Record<
    string,
    {
      weight: number;
      previous_weight: number;
      evaluated: number;
      degradation_detected: boolean;
      note: string;
    }
  >;
}

export interface RollingWindowMetric {
  window: number;
  evaluated: number;
  hits: number;
  misses: number;
  hit_rate: number;
}

export interface StrategyPerformance {
  strategy_id: string;
  strategy_name: string;
  total_predictions: number;
  evaluated_predictions: number;
  pending_predictions: number;
  abstained_predictions: number;
  hits: number;
  misses: number;
  hit_rate: number;
  miss_rate: number;
  recent_20_hit_rate: number;
  recent_20_evaluated: number;
  best_hit_streak: number;
  worst_miss_streak: number;
  current_consecutive_hits: number;
  current_consecutive_misses: number;
  rolling: Record<'last_10' | 'last_20' | 'last_50' | 'last_100', RollingWindowMetric>;
  log_loss: number | null;
  brier_score: number | null;
  ci_95_low_pct: number;
  ci_95_high_pct: number;
  sample_sufficient: boolean;
}

export interface VisualBarBlock {
  id: string;
  position: number;
  suggested_outcome: SuggestedOutcome;
  actual_outcome: Outcome | null;
  strategy_id: string;
  strategy_name: string;
  status: 'HIT' | 'MISS' | 'PENDING';
  created_at: string;
  evaluated_at: string | null;
  estimated_probability: number;
  probs: Record<Outcome, number>;
}

export interface EvolutionPoint {
  index: number;
  position: number;
  cumulative_hit_rate: number;
  rolling_20_hit_rate: number;
}

export interface StrategyDiagnostic {
  model_id: string;
  model_name: string;
  prediction: SuggestedOutcome;
  probabilities: Record<Outcome, number>;
  data_used: number;
  statistical_confidence: number;
  confidence_label: string;
  sufficient_evidence: boolean;
  justification: string;
  historical_metrics: Record<string, unknown>;
  details: Record<string, any>;
}

export interface AuditPredictionRecord {
  id: string;
  position: number;
  created_at: string;
  model_version: string;
  strategy_id: string;
  strategy_name: string;
  suggested_outcome: SuggestedOutcome;
  prob_p: number;
  prob_b: number;
  prob_t: number;
  confidence: number;
  confidence_label: string;
  sufficient_evidence: number;
  actual_outcome: Outcome | null;
  evaluation_status: 'PENDING' | 'HIT' | 'MISS' | 'ABSTAINED';
  is_correct: number | null;
  evaluated_at: string | null;
  superseded_by_revision: number;
}

export interface AuditRevision {
  revision_id: string;
  position: number;
  old_outcome: Outcome;
  new_outcome: Outcome;
  reason: string;
  affected_prediction_ids: string[];
  prior_records_count: number;
  created_at: string;
}

export interface DashboardResponse {
  engine_version: string;
  next_position: number;
  total_rounds: number;
  last_round: RoundRecord | null;
  distribution: {
    counts: Record<Outcome, number>;
    percent: Record<Outcome, number>;
    theoretical_percent: Record<Outcome, number>;
  };
  rounds: RoundRecord[];
  intelligent_prediction_engine: EnsembleState;
  ensemble_performance: StrategyPerformance;
  visual_history_bar: VisualBarBlock[];
  accuracy_evolution: EvolutionPoint[];
  strategies_comparison: StrategyPerformance[];
  strategy_diagnostics: StrategyDiagnostic[];
  audit_predictions: AuditPredictionRecord[];
  audit_revisions: AuditRevision[];
  model_registry: Record<string, any>;
}

export interface BacktestStrategySummary {
  strategy_id: string;
  strategy_name: string;
  evaluated: number;
  abstained: number;
  hits: number;
  misses: number;
  hit_rate: number;
  ci_95_low_pct: number;
  ci_95_high_pct: number;
  log_loss: number | null;
  brier_score: number | null;
  ece: number | null;
  calibration_bins: Array<{
    bin_range: string;
    count: number;
    avg_confidence: number;
    empirical_accuracy: number;
  }>;
  p_value_vs_theoretical: number;
  statistically_beats_reference: boolean;
  beats_reference_log_loss: boolean;
}

export interface BacktestResponse {
  ok: boolean;
  message?: string;
  total_rounds: number;
  warmup_rounds?: number;
  steps_evaluated: number;
  baselines: {
    theoretical_bac_bo?: {
      name: string;
      hit_rate: number;
      expected_pb_pct: number;
      log_loss: number;
      brier_score: number;
    };
    majority_class?: {
      name: string;
      hit_rate: number;
      log_loss: number;
      brier_score: number;
    };
  };
  strategies: BacktestStrategySummary[];
}
