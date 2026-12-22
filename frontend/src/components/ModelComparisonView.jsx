import React from 'react';

function fmtDelta(val, unit = '') {
  if (val === undefined || val === null || Number.isNaN(Number(val))) return '—';
  const num = Number(val);
  const sign = num > 0 ? '+' : '';
  return `${sign}${num.toFixed(2)}${unit}`;
}

export default function ModelComparisonView({ comparisonData }) {
  if (!comparisonData) {
    return (
      <div className="glass-panel rounded-2xl p-8 text-center text-slate-400">
        Loading experimental comparison data...
      </div>
    );
  }

  const {
    model_a_pretrained,
    model_b_baseline,
    model_b_improved,
    improvement_delta,
    cross_dataset_evaluation,
    held_out_distribution,
  } = comparisonData;

  if (!model_a_pretrained || !model_b_baseline || !model_b_improved) {
    return (
      <div className="glass-panel rounded-2xl p-8 text-center text-rose-300 border border-rose-500/30">
        Comparison report schema mismatch. Re-run <code>python -m models.evaluate</code> to regenerate reports.
      </div>
    );
  }

  const metricsA = model_a_pretrained.metrics;
  const metricsBBase = model_b_baseline.metrics;
  const metricsBImp = model_b_improved.metrics;
  const cmA = model_a_pretrained.confusion_matrix;
  const cmBBase = model_b_baseline.confusion_matrix;
  const cmBImp = model_b_improved.confusion_matrix;

  const rocDelta = metricsBImp.roc_auc - metricsBBase.roc_auc;
  const balAccDelta = metricsBImp.balanced_accuracy - metricsBBase.balanced_accuracy;
  const eerDelta = metricsBImp.equal_error_rate - metricsBBase.equal_error_rate;

  const realCount = held_out_distribution?.real ?? (cmA.true_negatives_real + cmA.false_positives_fake);
  const fakeCount = held_out_distribution?.fake ?? (cmA.false_negatives_real + cmA.true_positives_fake);

  return (
    <div className="space-y-8">
      {/* Overview Header */}
      <div className="glass-panel rounded-2xl p-6 sm:p-8 border border-slate-800">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <div className="text-xs uppercase font-mono tracking-wider text-emerald-400 mb-1">
              Controlled Empirical Study
            </div>
            <h2 className="text-2xl sm:text-3xl font-extrabold text-white">
              Model A vs Model B Baseline vs Model B Improved
            </h2>
            <p className="text-sm text-slate-400 mt-1 max-w-2xl leading-relaxed">
              All three models were evaluated on the exact same locked held-out test split with zero data leakage.
              Every metric is loaded directly from PyTorch evaluation reports.
            </p>
          </div>

          <div className="bg-slate-900/90 px-4 py-3 rounded-xl border border-slate-800 text-right">
            <div className="text-xs text-slate-400 font-mono">Held-Out Test Set</div>
            <div className="text-xl font-bold text-white mt-0.5">
              {comparisonData.held_out_test_samples} Samples
            </div>
            <div className="text-[11px] text-slate-400">
              {realCount} REAL • {fakeCount} FAKE (16kHz Mono)
            </div>
          </div>
        </div>
      </div>

      {/* Three-Way Highlight Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        {/* Model A Card */}
        <div className="glass-card rounded-2xl p-6 border border-slate-800 relative overflow-hidden">
          <div className="flex items-center justify-between mb-4">
            <div>
              <span className="text-xs font-mono uppercase bg-slate-800 text-slate-300 px-2 py-0.5 rounded">
                Pretrained Baseline
              </span>
              <h3 className="text-xl font-bold text-white mt-2">Model A</h3>
            </div>
            <div className="text-3xl font-black font-mono text-slate-400">
              {metricsA.accuracy}%
            </div>
          </div>
          <p className="text-xs text-slate-400 mb-4 leading-relaxed">
            Out-of-the-box CNN baseline without domain fine-tuning. Threshold τ = {model_a_pretrained.threshold_used}.
          </p>
          <div className="grid grid-cols-3 gap-2 pt-4 border-t border-slate-800 text-center font-mono">
            <div className="bg-slate-900/80 p-2 rounded">
              <div className="text-[10px] text-slate-500">FPR</div>
              <div className="text-sm font-bold text-slate-300">{metricsA.false_positive_rate}%</div>
            </div>
            <div className="bg-slate-900/80 p-2 rounded">
              <div className="text-[10px] text-slate-500">FNR</div>
              <div className="text-sm font-bold text-rose-400">{metricsA.false_negative_rate}%</div>
            </div>
            <div className="bg-slate-900/80 p-2 rounded">
              <div className="text-[10px] text-slate-500">ROC-AUC</div>
              <div className="text-sm font-bold text-slate-300">{metricsA.roc_auc}</div>
            </div>
          </div>
        </div>

        {/* Model B Colab Baseline Card */}
        <div className="glass-card rounded-2xl p-6 border border-amber-500/30 relative overflow-hidden">
          <div className="flex items-center justify-between mb-4">
            <div>
              <span className="text-xs font-mono uppercase bg-amber-500/20 text-amber-300 px-2 py-0.5 rounded">
                Uncalibrated Baseline
              </span>
              <h3 className="text-xl font-bold text-white mt-2">Model B (Colab)</h3>
            </div>
            <div className="text-3xl font-black font-mono text-amber-400">
              {metricsBBase.accuracy}%
            </div>
          </div>
          <p className="text-xs text-slate-400 mb-4 leading-relaxed">
            Existing Colab CNN-BiLSTM checkpoint at default τ = {model_b_baseline.threshold_used}. Predicts FAKE on all test clips ({metricsBBase.false_positive_rate}% FPR).
          </p>
          <div className="grid grid-cols-3 gap-2 pt-4 border-t border-slate-800 text-center font-mono">
            <div className="bg-slate-900/80 p-2 rounded">
              <div className="text-[10px] text-slate-500">FPR</div>
              <div className="text-sm font-bold text-rose-400">{metricsBBase.false_positive_rate}%</div>
            </div>
            <div className="bg-slate-900/80 p-2 rounded">
              <div className="text-[10px] text-slate-500">FNR</div>
              <div className="text-sm font-bold text-emerald-400">{metricsBBase.false_negative_rate}%</div>
            </div>
            <div className="bg-slate-900/80 p-2 rounded">
              <div className="text-[10px] text-slate-500">ROC-AUC</div>
              <div className="text-sm font-bold text-amber-300">{metricsBBase.roc_auc}</div>
            </div>
          </div>
        </div>

        {/* Model B Improved Card */}
        <div className="glass-card rounded-2xl p-6 border border-emerald-500/30 relative overflow-hidden glow-emerald">
          <div className="flex items-center justify-between mb-4">
            <div>
              <span className="text-xs font-mono uppercase bg-emerald-500/20 text-emerald-300 px-2 py-0.5 rounded font-bold">
                Improved (Recommended)
              </span>
              <h3 className="text-xl font-bold text-white mt-2">Model B (v2.0)</h3>
            </div>
            <div className="text-3xl font-black font-mono text-emerald-400">
              {metricsBImp.accuracy}%
            </div>
          </div>
          <p className="text-xs text-slate-300 mb-4 leading-relaxed">
            Fine-tuned CNN-BiLSTM with unified 64-band Log-Mel features and validation-calibrated τ = {model_b_improved.threshold_used}.
          </p>
          <div className="grid grid-cols-3 gap-2 pt-4 border-t border-slate-800 text-center font-mono">
            <div className="bg-slate-900/80 p-2 rounded">
              <div className="text-[10px] text-slate-400">FPR</div>
              <div className="text-sm font-bold text-amber-300">{metricsBImp.false_positive_rate}%</div>
            </div>
            <div className="bg-slate-900/80 p-2 rounded">
              <div className="text-[10px] text-slate-400">FNR</div>
              <div className="text-sm font-bold text-emerald-400">{metricsBImp.false_negative_rate}%</div>
            </div>
            <div className="bg-slate-900/80 p-2 rounded">
              <div className="text-[10px] text-slate-400">ROC-AUC</div>
              <div className="text-sm font-bold text-emerald-400">{metricsBImp.roc_auc}</div>
            </div>
          </div>
        </div>
      </div>

      {/* Detailed Metrics Table */}
      <div className="glass-panel rounded-2xl p-6 sm:p-8 border border-slate-800">
        <h3 className="text-lg font-bold text-white mb-4 flex items-center space-x-2">
          <span>Detailed Performance Comparison</span>
          <span className="text-xs text-slate-500 font-mono font-normal">(Delta = Improved vs Model B Baseline)</span>
        </h3>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-slate-800 text-xs font-mono text-slate-400 uppercase">
                <th className="py-3 px-4">Evaluation Metric</th>
                <th className="py-3 px-4">Model A (Pretrained)</th>
                <th className="py-3 px-4">Model B (Colab Base)</th>
                <th className="py-3 px-4">Model B (Improved)</th>
                <th className="py-3 px-4 text-right">Delta vs Baseline</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono text-xs sm:text-sm">
              <tr>
                <td className="py-3.5 px-4 font-sans font-medium text-slate-200">Accuracy</td>
                <td className="py-3.5 px-4 text-slate-400">{metricsA.accuracy}%</td>
                <td className="py-3.5 px-4 text-amber-300">{metricsBBase.accuracy}%</td>
                <td className="py-3.5 px-4 text-emerald-400 font-bold">{metricsBImp.accuracy}%</td>
                <td className="py-3.5 px-4 text-right text-emerald-400 font-bold">
                  {fmtDelta(improvement_delta.accuracy_delta_percentage_points, ' pp')}
                </td>
              </tr>
              <tr>
                <td className="py-3.5 px-4 font-sans font-medium text-slate-200">Balanced Accuracy</td>
                <td className="py-3.5 px-4 text-slate-400">{metricsA.balanced_accuracy}%</td>
                <td className="py-3.5 px-4 text-amber-300">{metricsBBase.balanced_accuracy}%</td>
                <td className="py-3.5 px-4 text-emerald-400 font-bold">{metricsBImp.balanced_accuracy}%</td>
                <td className="py-3.5 px-4 text-right text-emerald-400 font-bold">
                  {fmtDelta(balAccDelta, ' pp')}
                </td>
              </tr>
              <tr>
                <td className="py-3.5 px-4 font-sans font-medium text-slate-200">95% Bootstrap CI</td>
                <td className="py-3.5 px-4 text-slate-400">[{metricsA.accuracy_95ci?.[0]}%, {metricsA.accuracy_95ci?.[1]}%]</td>
                <td className="py-3.5 px-4 text-amber-300">[{metricsBBase.accuracy_95ci?.[0]}%, {metricsBBase.accuracy_95ci?.[1]}%]</td>
                <td className="py-3.5 px-4 text-emerald-400 font-bold">[{metricsBImp.accuracy_95ci?.[0]}%, {metricsBImp.accuracy_95ci?.[1]}%]</td>
                <td className="py-3.5 px-4 text-right text-slate-400">n = {comparisonData.held_out_test_samples}</td>
              </tr>
              <tr>
                <td className="py-3.5 px-4 font-sans font-medium text-slate-200">Precision</td>
                <td className="py-3.5 px-4 text-slate-400">{metricsA.precision}%</td>
                <td className="py-3.5 px-4 text-amber-300">{metricsBBase.precision}%</td>
                <td className="py-3.5 px-4 text-emerald-400 font-bold">{metricsBImp.precision}%</td>
                <td className="py-3.5 px-4 text-right text-emerald-400 font-bold">
                  {fmtDelta(improvement_delta.precision_delta, ' pp')}
                </td>
              </tr>
              <tr>
                <td className="py-3.5 px-4 font-sans font-medium text-slate-200">Recall</td>
                <td className="py-3.5 px-4 text-slate-400">{metricsA.recall}%</td>
                <td className="py-3.5 px-4 text-amber-300">{metricsBBase.recall}%</td>
                <td className="py-3.5 px-4 text-emerald-400 font-bold">{metricsBImp.recall}%</td>
                <td className="py-3.5 px-4 text-right text-amber-300 font-bold">
                  {fmtDelta(improvement_delta.recall_delta, ' pp')}
                </td>
              </tr>
              <tr>
                <td className="py-3.5 px-4 font-sans font-medium text-slate-200">F1-Score</td>
                <td className="py-3.5 px-4 text-slate-400">{metricsA.f1_score}%</td>
                <td className="py-3.5 px-4 text-amber-300">{metricsBBase.f1_score}%</td>
                <td className="py-3.5 px-4 text-emerald-400 font-bold">{metricsBImp.f1_score}%</td>
                <td className="py-3.5 px-4 text-right text-emerald-400 font-bold">
                  {fmtDelta(improvement_delta.f1_score_delta, ' pp')}
                </td>
              </tr>
              <tr>
                <td className="py-3.5 px-4 font-sans font-medium text-slate-200">ROC-AUC</td>
                <td className="py-3.5 px-4 text-slate-400">{metricsA.roc_auc}</td>
                <td className="py-3.5 px-4 text-amber-300">{metricsBBase.roc_auc}</td>
                <td className="py-3.5 px-4 text-emerald-400 font-bold">{metricsBImp.roc_auc}</td>
                <td className="py-3.5 px-4 text-right text-amber-300 font-bold">
                  {rocDelta > 0 ? `+${rocDelta.toFixed(4)}` : rocDelta.toFixed(4)}
                </td>
              </tr>
              <tr>
                <td className="py-3.5 px-4 font-sans font-medium text-slate-200">False Positive Rate (FPR)</td>
                <td className="py-3.5 px-4 text-slate-400">{metricsA.false_positive_rate}%</td>
                <td className="py-3.5 px-4 text-rose-400 font-bold">{metricsBBase.false_positive_rate}%</td>
                <td className="py-3.5 px-4 text-amber-300 font-bold">{metricsBImp.false_positive_rate}%</td>
                <td className="py-3.5 px-4 text-right text-emerald-400 font-bold">
                  {fmtDelta(-improvement_delta.fpr_reduction, ' pp')}
                </td>
              </tr>
              <tr>
                <td className="py-3.5 px-4 font-sans font-medium text-slate-200">False Negative Rate (FNR)</td>
                <td className="py-3.5 px-4 text-rose-400 font-bold">{metricsA.false_negative_rate}%</td>
                <td className="py-3.5 px-4 text-emerald-400">{metricsBBase.false_negative_rate}%</td>
                <td className="py-3.5 px-4 text-amber-300 font-bold">{metricsBImp.false_negative_rate}%</td>
                <td className="py-3.5 px-4 text-right text-amber-300 font-bold">
                  {fmtDelta(-improvement_delta.fnr_reduction, ' pp')}
                </td>
              </tr>
              <tr>
                <td className="py-3.5 px-4 font-sans font-medium text-slate-200">Equal Error Rate (EER)</td>
                <td className="py-3.5 px-4 text-slate-400">{metricsA.equal_error_rate}%</td>
                <td className="py-3.5 px-4 text-amber-300">{metricsBBase.equal_error_rate}%</td>
                <td className="py-3.5 px-4 text-slate-200 font-bold">{metricsBImp.equal_error_rate}%</td>
                <td className="py-3.5 px-4 text-right text-amber-300">
                  {fmtDelta(eerDelta, ' pp')}
                </td>
              </tr>
              <tr>
                <td className="py-3.5 px-4 font-sans font-medium text-slate-200">Decision Threshold</td>
                <td className="py-3.5 px-4 text-slate-400">{model_a_pretrained.threshold_used}</td>
                <td className="py-3.5 px-4 text-amber-300">{model_b_baseline.threshold_used}</td>
                <td className="py-3.5 px-4 text-emerald-400 font-bold">{model_b_improved.threshold_used}</td>
                <td className="py-3.5 px-4 text-right text-slate-400">Validation-calibrated</td>
              </tr>
              <tr>
                <td className="py-3.5 px-4 font-sans font-medium text-slate-200">Avg Latency / Throughput</td>
                <td className="py-3.5 px-4 text-slate-400">{model_a_pretrained.efficiency.avg_latency_ms} ms</td>
                <td className="py-3.5 px-4 text-amber-300">{model_b_baseline.efficiency.avg_latency_ms} ms</td>
                <td className="py-3.5 px-4 text-slate-200 font-bold">{model_b_improved.efficiency.avg_latency_ms} ms</td>
                <td className="py-3.5 px-4 text-right text-slate-400">
                  {model_b_improved.efficiency.throughput_samples_per_sec} clips/sec
                </td>
              </tr>
              <tr>
                <td className="py-3.5 px-4 font-sans font-medium text-slate-200">Parameters</td>
                <td className="py-3.5 px-4 text-slate-400">{model_a_pretrained.efficiency.parameter_count?.toLocaleString()}</td>
                <td className="py-3.5 px-4 text-amber-300">{model_b_baseline.efficiency.parameter_count?.toLocaleString()}</td>
                <td className="py-3.5 px-4 text-slate-200 font-bold">{model_b_improved.efficiency.parameter_count?.toLocaleString()}</td>
                <td className="py-3.5 px-4 text-right text-slate-400">Preserved CNN-BiLSTM</td>
              </tr>
            </tbody>
          </table>
        </div>

        <div className="mt-4 p-3 rounded-xl bg-amber-500/10 border border-amber-500/25 text-xs text-amber-200/90 leading-relaxed">
          <strong>Statistical Limitation:</strong> With only {comparisonData.held_out_test_samples} held-out test segments, accuracy changes in steps of {(100 / Math.max(comparisonData.held_out_test_samples, 1)).toFixed(2)} percentage points per sample and bootstrap confidence intervals overlap. Fine-tuning changed {improvement_delta.changed_predictions_count} of {comparisonData.held_out_test_samples} predictions from FAKE to REAL, sharply reducing FPR from {metricsBBase.false_positive_rate}% to {metricsBImp.false_positive_rate}% while reducing ROC-AUC from {metricsBBase.roc_auc} to {metricsBImp.roc_auc}.
        </div>
      </div>

      {/* Side-by-Side Confusion Matrices */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        {[
          { title: 'Model A Confusion Matrix', tag: 'Pretrained', cm: cmA, desc: `TN=${cmA.true_negatives_real}, FP=${cmA.false_positives_fake}, FN=${cmA.false_negatives_real}, TP=${cmA.true_positives_fake}` },
          { title: 'Model B (Colab Base)', tag: 'τ = 0.5', cm: cmBBase, desc: `TN=${cmBBase.true_negatives_real}, FP=${cmBBase.false_positives_fake}, FN=${cmBBase.false_negatives_real}, TP=${cmBBase.true_positives_fake}` },
          { title: 'Model B (Improved)', tag: `τ = ${model_b_improved.threshold_used}`, cm: cmBImp, desc: `TN=${cmBImp.true_negatives_real}, FP=${cmBImp.false_positives_fake}, FN=${cmBImp.false_negatives_real}, TP=${cmBImp.true_positives_fake}` },
        ].map(({ title, tag, cm, desc }) => (
          <div key={title} className="glass-panel rounded-2xl p-6 border border-slate-800">
            <h4 className="text-sm font-bold text-white mb-2 flex items-center justify-between">
              <span>{title}</span>
              <span className="text-xs text-slate-400 font-mono">{tag}</span>
            </h4>
            <p className="text-xs text-slate-400 mb-4 font-mono">{desc}</p>

            <div className="grid grid-cols-2 gap-3 font-mono text-center">
              <div className="bg-slate-900/90 p-3 rounded-xl border border-emerald-500/30">
                <div className="text-[11px] text-slate-400">TN</div>
                <div className="text-2xl font-bold text-emerald-400 mt-1">{cm.true_negatives_real}</div>
                <div className="text-[10px] text-slate-500 mt-1">Real → REAL</div>
              </div>
              <div className="bg-slate-900/90 p-3 rounded-xl border border-amber-500/30">
                <div className="text-[11px] text-amber-300">FP</div>
                <div className="text-2xl font-bold text-amber-400 mt-1">{cm.false_positives_fake}</div>
                <div className="text-[10px] text-slate-500 mt-1">Real → FAKE</div>
              </div>
              <div className="bg-slate-900/90 p-3 rounded-xl border border-rose-500/30">
                <div className="text-[11px] text-rose-400">FN</div>
                <div className="text-2xl font-bold text-rose-400 mt-1">{cm.false_negatives_real}</div>
                <div className="text-[10px] text-slate-500 mt-1">Fake → REAL</div>
              </div>
              <div className="bg-slate-900/90 p-3 rounded-xl border border-emerald-500/30">
                <div className="text-[11px] text-emerald-300">TP</div>
                <div className="text-2xl font-bold text-emerald-400 mt-1">{cm.true_positives_fake}</div>
                <div className="text-[10px] text-slate-500 mt-1">Fake → FAKE</div>
              </div>
            </div>
          </div>
        ))}
      </div>

      {/* Cross-Dataset Evaluation Box */}
      {cross_dataset_evaluation && cross_dataset_evaluation.available && (
        <div className="glass-panel rounded-2xl p-6 sm:p-8 border border-slate-800">
          <div className="flex items-center space-x-2 text-xs font-mono uppercase text-cyan-400 mb-1">
            <span>🌐</span>
            <span>Out-of-Distribution Cross-Dataset Evaluation</span>
          </div>
          <h4 className="text-lg font-bold text-white mb-2">
            Generalization to Unseen Speech Synthesizers (zo9999 ElevenLabs, n = {cross_dataset_evaluation.sample_count})
          </h4>
          <p className="text-xs text-slate-400 leading-relaxed mb-4 max-w-3xl">
            Audio clips from ElevenLabs Aria & Rachel voices were withheld during both training and standard testing (note: fake-only sample, n = {cross_dataset_evaluation.sample_count}, so ROC-AUC is undefined / reported as 0.5000).
          </p>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 font-mono text-xs">
            <div className="bg-slate-900/80 p-4 rounded-xl border border-slate-800">
              <div className="text-slate-400 font-sans font-semibold mb-2">Model A (Pretrained on Unseen Source)</div>
              <div>Accuracy: <span className="font-bold text-slate-200">{cross_dataset_evaluation.model_a_cross_metrics?.accuracy}%</span></div>
              <div>Recall: <span className="font-bold text-slate-200">{cross_dataset_evaluation.model_a_cross_metrics?.recall}%</span></div>
            </div>

            <div className="bg-slate-900/80 p-4 rounded-xl border border-emerald-500/30">
              <div className="text-emerald-400 font-sans font-semibold mb-2">Model B (Improved on Unseen Source)</div>
              <div>Accuracy: <span className="font-bold text-emerald-400">{cross_dataset_evaluation.model_b_cross_metrics?.accuracy}%</span></div>
              <div>Recall: <span className="font-bold text-emerald-400">{cross_dataset_evaluation.model_b_cross_metrics?.recall}%</span></div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
