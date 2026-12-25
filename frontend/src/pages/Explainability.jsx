import React, { useState, useEffect, useRef, useCallback } from 'react';
import { listExperiments, getExplanations, retryOnWakeup } from '../services/api';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts';
import { Lightbulb, AlertCircle, RefreshCw, Info, RotateCcw } from 'lucide-react';
import HelpTooltip from '../components/HelpTooltip';

const COLORS = ['#3b82f6','#8b5cf6','#06b6d4','#10b981','#f59e0b','#ef4444','#64748b','#ec4899'];

export default function Explainability() {
  const [experiments, setExperiments] = useState([]);
  const [selectedExpId, setSelectedExpId] = useState('');
  const [importance, setImportance] = useState(null);
  const [loading, setLoading] = useState(false);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [error, setError] = useState(null);
  const [experimentsLoading, setExperimentsLoading] = useState(true);
  const [experimentsError, setExperimentsError] = useState(null);

  const abortControllerRef = useRef(null);
  const requestSeqRef = useRef(0);

  const loadExperiments = useCallback(() => {
    let cancelled = false;
    setExperimentsLoading(true);
    setExperimentsError(null);
    retryOnWakeup(() => listExperiments(), { isCancelled: () => cancelled })
      .then(r => {
        if (cancelled) return;
        const completed = (r.data || []).filter(e => e.status === 'completed');
        setExperiments(completed);
        setSelectedExpId(prev => {
          if (prev && completed.some(e => e.id === prev)) return prev;
          return completed.length > 0 ? completed[0].id : '';
        });
      })
      .catch(e => {
        if (!cancelled) {
          setExperimentsError(e?.message || 'Could not load completed experiments.');
        }
      })
      .finally(() => {
        if (!cancelled) setExperimentsLoading(false);
      });
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    return loadExperiments();
  }, [loadExperiments]);

  const fetchExplanations = useCallback((expId, { refresh = false } = {}) => {
    if (!expId) return;

    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }
    const controller = new AbortController();
    abortControllerRef.current = controller;
    const reqId = ++requestSeqRef.current;

    setLoading(true);
    setIsRefreshing(refresh);
    setError(null);
    if (!refresh) {
      setImportance(null);
    }

    getExplanations(expId, { refresh, signal: controller.signal })
      .then(r => {
        if (reqId !== requestSeqRef.current) return;
        setImportance(r.data);
      })
      .catch(e => {
        if (
          reqId !== requestSeqRef.current ||
          e?.code === 'ERR_CANCELED' ||
          e?.name === 'CanceledError'
        ) {
          return;
        }
        setImportance(null);
        setError(e?.message || 'Failed to compute feature importance.');
      })
      .finally(() => {
        if (reqId === requestSeqRef.current) {
          setLoading(false);
          setIsRefreshing(false);
        }
      });
  }, []);

  useEffect(() => {
    if (!selectedExpId) {
      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
      }
      requestSeqRef.current += 1;
      setLoading(false);
      setIsRefreshing(false);
      setError(null);
      setImportance(null);
      return;
    }

    fetchExplanations(selectedExpId, { refresh: false });

    return () => {
      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
      }
    };
  }, [selectedExpId, fetchExplanations]);

  const exp = experiments.find(e => e.id === selectedExpId);
  const top20 = importance?.importances?.slice(0, 20) || [];
  const maxImp = top20.length > 0 ? Math.max(...top20.map(f => Math.abs(f.importance || 0)), 1e-9) : 1;
  const hasStd = top20.some(f => f.std !== undefined && f.std !== null);

  return (
    <div>
      <div className="flex items-center gap-2">
        <h1 className="page-title">Explainability</h1>
        <HelpTooltip text="Explore global and per-feature explanations for completed model experiments." />
      </div>
      <p className="page-sub">Understand which features most influence model predictions.</p>

      <div className="info-box mb-6">
        <Info size={14} className="shrink-0 mt-0.5" />
        <span>
          Feature importance is computed using <strong>SHAP</strong> (for compatible tree and linear models) or efficient <strong>permutation importance</strong> (e.g., for KNN and neural models).
          High importance indicates model reliance or statistical association, not causation.
        </span>
      </div>

      <div className="card mb-6">
        <div className="flex flex-wrap items-end gap-4">
          <div className="flex-1 min-w-[240px]">
            <label className="label">Select Completed Experiment</label>
            {experimentsLoading ? (
              <div className="skeleton h-10 rounded-lg" />
            ) : (
              <select
                className="select-field"
                value={selectedExpId}
                onChange={e => setSelectedExpId(e.target.value)}
                disabled={experiments.length === 0}
              >
                <option value="">— Select experiment —</option>
                {experiments.map(e => (
                  <option key={e.id} value={e.id}>
                    {e.model_name} on {e.dataset_name} (target: {e.target_column})
                  </option>
                ))}
              </select>
            )}
          </div>
          <button
            type="button"
            onClick={() => fetchExplanations(selectedExpId, { refresh: true })}
            disabled={!selectedExpId || loading || experimentsLoading}
            className="btn-secondary flex items-center gap-1.5"
            title="Recompute feature importance from model"
          >
            <RefreshCw size={14} className={isRefreshing ? 'animate-spin' : ''} />
            <span>Refresh</span>
          </button>
        </div>
      </div>

      {experimentsError && (
        <div className="error-box mb-4 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <AlertCircle size={14} className="shrink-0" />
            <span>{experimentsError}</span>
          </div>
          <button type="button" onClick={loadExperiments} className="btn-secondary text-xs py-1 px-2.5 flex items-center gap-1">
            <RotateCcw size={12} />
            <span>Retry</span>
          </button>
        </div>
      )}

      {!experimentsLoading && !experimentsError && experiments.length === 0 && (
        <div className="card text-center py-12 text-slate-400">
          <Lightbulb size={40} className="mx-auto mb-3 opacity-40" />
          <div className="text-sm">No completed experiments. Train models in Model Lab first.</div>
        </div>
      )}

      {error && (
        <div className="error-box mb-4 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <AlertCircle size={14} className="shrink-0" />
            <span>{error}</span>
          </div>
          {selectedExpId && (
            <button
              type="button"
              onClick={() => fetchExplanations(selectedExpId, { refresh: isRefreshing })}
              disabled={loading}
              className="btn-secondary text-xs py-1 px-2.5 flex items-center gap-1 shrink-0"
            >
              <RotateCcw size={12} />
              <span>Retry</span>
            </button>
          )}
        </div>
      )}

      {loading && (
        <div className="card">
          <div className="text-sm text-blue-600 mb-4 flex items-center gap-2">
            <RefreshCw size={14} className="animate-spin" />
            <span>
              {isRefreshing
                ? `Recomputing feature importance for ${exp?.model_name || 'selected model'}…`
                : `Computing feature importance for ${exp?.model_name || 'selected model'}…`}
            </span>
          </div>
          <div className="space-y-2">{[...Array(8)].map((_, i) => <div key={i} className="skeleton h-8 rounded" />)}</div>
        </div>
      )}

      {importance && !loading && (
        <>
          <div className="card mb-6">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <div>
                <h2 className="section-title mb-0">Feature Importance</h2>
                <div className="text-xs text-slate-500 mt-0.5">
                  {importance.model_name || exp?.model_name} on {importance.dataset_name || exp?.dataset_name}
                  {(importance.target_column || exp?.target_column) ? ` (target: ${importance.target_column || exp?.target_column})` : ''}
                </div>
              </div>
              <div className="flex items-center gap-2">
                {importance.cached && <span className="badge badge-gray">Cached</span>}
                <span className="badge badge-blue">{importance.method}</span>
              </div>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mb-4">
              <div className="bg-slate-50 border border-slate-200 rounded-lg px-3 py-2">
                <div className="text-[11px] uppercase tracking-wide text-slate-400">Method</div>
                <div className="text-sm font-semibold text-slate-800 capitalize">
                  {importance.method}
                  {importance.fallback_used && importance.method === 'permutation' ? ' (model-agnostic)' : ''}
                </div>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded-lg px-3 py-2">
                <div className="text-[11px] uppercase tracking-wide text-slate-400">Samples Used</div>
                <div className="text-sm font-semibold text-slate-800">
                  {importance.samples_used != null ? importance.samples_used.toLocaleString() : '—'}
                </div>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded-lg px-3 py-2">
                <div className="text-[11px] uppercase tracking-wide text-slate-400">Permutation Repeats</div>
                <div className="text-sm font-semibold text-slate-800">
                  {importance.n_repeats != null ? importance.n_repeats : 'N/A'}
                </div>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded-lg px-3 py-2">
                <div className="text-[11px] uppercase tracking-wide text-slate-400">Encoded Features</div>
                <div className="text-sm font-semibold text-slate-800">
                  {importance.feature_count || top20.length}
                </div>
              </div>
            </div>

            {importance.interpretation && (
              <div className="bg-blue-50/70 border border-blue-200 rounded-lg px-3.5 py-2.5 text-xs text-slate-700 mb-4 leading-relaxed">
                <strong className="text-blue-900">Interpretation:</strong> {importance.interpretation}
              </div>
            )}

            <p className="text-xs text-slate-500 mb-4">
              {importance.method === 'SHAP'
                ? 'Mean |SHAP value| across representative samples — larger values indicate stronger impact on model predictions.'
                : importance.method === 'permutation'
                  ? 'Drop in model accuracy or increase in RMSE when each feature is shuffled across a representative sample.'
                  : 'Model built-in feature importance derived directly from the trained model structure.'}
            </p>

            {top20.length === 0 ? (
              <div className="text-sm text-slate-500 py-8 text-center">
                No non-zero feature importances were returned for this model.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height={Math.max(250, top20.length * 28)}>
                <BarChart data={[...top20].reverse()} layout="vertical">
                  <XAxis type="number" tick={{ fontSize: 10 }} />
                  <YAxis type="category" dataKey="feature" tick={{ fontSize: 10 }} width={180} />
                  <Tooltip formatter={v => [typeof v === 'number' ? v.toFixed(6) : v, 'Importance']} />
                  <Bar dataKey="importance" radius={[0,4,4,0]}>
                    {[...top20].reverse().map((_, i) => (
                      <Cell key={i} fill={COLORS[i % COLORS.length]} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>

          {top20.length > 0 && (
            <div className="card">
              <h2 className="section-title">Top Features Table</h2>
              <div className="overflow-x-auto">
                <table className="w-full">
                  <thead><tr>
                    <th className="table-th">Rank</th>
                    <th className="table-th">Feature</th>
                    <th className="table-th">Importance</th>
                    {hasStd && <th className="table-th">Std Dev</th>}
                    <th className="table-th">Relative</th>
                  </tr></thead>
                  <tbody>
                    {top20.map((f, i) => (
                      <tr key={f.feature} className="hover:bg-slate-50">
                        <td className="table-td text-slate-400">#{i+1}</td>
                        <td className="table-td font-mono text-xs">{f.feature}</td>
                        <td className="table-td font-semibold">{f.importance?.toFixed(6)}</td>
                        {hasStd && (
                          <td className="table-td text-xs text-slate-500">
                            {f.std != null ? `±${Number(f.std).toFixed(6)}` : '—'}
                          </td>
                        )}
                        <td className="table-td">
                          <div className="flex items-center gap-2">
                            <div className="progress-bar flex-1 max-w-24">
                              <div className="progress-fill" style={{ width: `${(Math.abs(f.importance) / maxImp) * 100}%`, background: COLORS[i % COLORS.length] }} />
                            </div>
                            <span className="text-xs text-slate-400">{((Math.abs(f.importance) / maxImp) * 100).toFixed(1)}%</span>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
