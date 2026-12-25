import React, { useState, useEffect, useCallback } from 'react';
import {
  listExperiments,
  predictSingle,
  getModelSchema,
  predictCsv,
  getPredictionHistory,
  getAllPredictionHistory,
  retryOnWakeup,
} from '../services/api';
import { Zap, AlertCircle, Upload, CheckCircle, Info, Clock } from 'lucide-react';
import HelpTooltip from '../components/HelpTooltip';

const KIND_LABELS = {
  numeric: 'Numeric',
  categorical: 'Categorical',
  boolean: 'Boolean',
  text: 'Text',
  date: 'Date',
  image_path: 'Image Path',
};

const TASK_LABELS = {
  binary_classification: 'Binary Classification',
  multiclass_classification: 'Multiclass Classification',
  regression: 'Regression',
  time_series: 'Time-Series Forecasting',
};

export default function Predictions() {
  const [experiments, setExperiments] = useState([]);
  const [selectedExpId, setSelectedExpId] = useState('');
  const [schema, setSchema] = useState(null);
  const [schemaLoading, setSchemaLoading] = useState(false);
  const [formValues, setFormValues] = useState({});
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [batchLoading, setBatchLoading] = useState(false);
  const [batchError, setBatchError] = useState(null);
  const [batchSuccess, setBatchSuccess] = useState('');
  const [batchFile, setBatchFile] = useState(null);
  const [experimentsLoading, setExperimentsLoading] = useState(true);
  const [history, setHistory] = useState([]);
  const [historyScope, setHistoryScope] = useState('all');

  useEffect(() => {
    let cancelled = false;
    retryOnWakeup(() => listExperiments(), { isCancelled: () => cancelled })
      .then(r => {
        if (cancelled) return;
        const done = r.data.filter(e => e.status === 'completed');
        setExperiments(done);
        if (done.length > 0) setSelectedExpId(done[0].id);
      })
      .catch(e => { if (!cancelled) setError(e.message); })
      .finally(() => { if (!cancelled) setExperimentsLoading(false); });
    return () => { cancelled = true; };
  }, []);

  const loadHistory = useCallback(async (expId, scope = historyScope) => {
    try {
      if (scope === 'selected' && expId) {
        const res = await getPredictionHistory(expId);
        setHistory(res.data || []);
      } else {
        const res = await getAllPredictionHistory();
        setHistory(res.data || []);
      }
    } catch {
      setHistory([]);
    }
  }, [historyScope]);

  useEffect(() => {
    loadHistory(selectedExpId, historyScope);
  }, [selectedExpId, historyScope, loadHistory]);

  useEffect(() => {
    if (!selectedExpId) return;
    setError(null);
    setBatchError(null);
    setBatchSuccess('');
    setPrediction(null);
    setSchema(null);
    setSchemaLoading(true);
    getModelSchema(selectedExpId)
      .then(r => {
        setSchema(r.data);
        const init = {};
        r.data.input_schema?.forEach(f => { init[f.column] = ''; });
        setFormValues(init);
      })
      .catch(e => setError(e.message))
      .finally(() => setSchemaLoading(false));
  }, [selectedExpId]);

  const handlePredict = async (event) => {
    if (event) event.preventDefault();
    if (!schema) return;
    setLoading(true);
    setError(null);
    setPrediction(null);

    const features = {};
    for (const f of schema.input_schema || []) {
      const raw = formValues[f.column];
      const trimmed = typeof raw === 'string' ? raw.trim() : raw;
      if (trimmed === '' || trimmed === null || trimmed === undefined) {
        continue;
      }
      if (f.kind === 'numeric' || f.input_type === 'number') {
        const parsed = Number(trimmed);
        if (!Number.isFinite(parsed)) {
          setError(`"${f.column}" expects a valid numeric value.`);
          setLoading(false);
          return;
        }
        features[f.column] = parsed;
      } else {
        features[f.column] = trimmed;
      }
    }

    try {
      const r = await predictSingle(selectedExpId, features);
      setPrediction(r.data);
      loadHistory(selectedExpId, historyScope);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const handleBatchPredict = async (event) => {
    event.preventDefault();
    setBatchError(null);
    setBatchSuccess('');

    if (!batchFile) {
      setBatchError('Choose a CSV file before starting batch prediction.');
      return;
    }

    setBatchLoading(true);
    try {
      const response = await predictCsv(selectedExpId, batchFile);
      const downloadUrl = URL.createObjectURL(response.data);
      const link = document.createElement('a');
      link.href = downloadUrl;
      link.download = `predictions_${selectedExpId.slice(0, 8)}.csv`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(downloadUrl), 1000);
      setBatchSuccess(`Batch predictions completed and downloaded for "${batchFile.name}".`);
      loadHistory(selectedExpId, historyScope);
    } catch (e) {
      setBatchError(`Batch prediction failed: ${e.message}`);
    } finally {
      setBatchLoading(false);
    }
  };

  const exp = experiments.find(e => e.id === selectedExpId);
  const currentTask = prediction?.task_type || schema?.task_type || exp?.task_type;
  const isClassification =
    prediction?.output_type === 'class' ||
    currentTask === 'binary_classification' ||
    currentTask === 'multiclass_classification';

  return (
    <div>
      <div className="flex items-center gap-2">
        <h1 className="page-title">Predictions</h1>
        <HelpTooltip text="Run single-record or batch predictions using a completed experiment’s saved model and preprocessing pipeline." />
      </div>
      <p className="page-sub">Run predictions on new data using trained model artifacts.</p>
      {experimentsLoading && <div className="card mb-4"><div className="skeleton h-10 rounded-lg" /></div>}

      {!experimentsLoading && experiments.length === 0 && (
        <div className="card text-center py-12 text-slate-400">
          <Zap size={40} className="mx-auto mb-3 opacity-40" />
          <div className="text-sm">No trained models available. Complete a training experiment first.</div>
        </div>
      )}

      {experiments.length > 0 && (
        <>
          <div className="card mb-6">
            <label className="label">Select Trained Model</label>
            <select className="select-field max-w-lg" value={selectedExpId} onChange={e => setSelectedExpId(e.target.value)}>
              {experiments.map(e => (
                <option key={e.id} value={e.id}>{e.model_name} — {e.dataset_name} (target: {e.target_column})</option>
              ))}
            </select>
            {exp && (
              <div className="mt-3 flex flex-wrap gap-4 text-xs text-slate-500">
                <span>Task: <strong>{TASK_LABELS[exp.task_type] || exp.task_type?.replace(/_/g, ' ')}</strong></span>
                <span>
                  Target: <strong>{exp.target_column}</strong>{' '}
                  ({exp.task_type === 'regression' || exp.task_type === 'time_series' ? 'Numerical' : 'Categorical'})
                </span>
                <span>Features: <strong>{exp.n_features}</strong></span>
                {exp.metrics && Object.entries(exp.metrics)
                  .filter(([k]) => !['confusion_matrix', 'class_names'].includes(k))
                  .slice(0, 3)
                  .map(([k, v]) => (
                    <span key={k}>{k}: <strong>{typeof v === 'number' ? v.toFixed(4) : v}</strong></span>
                  ))}
              </div>
            )}
          </div>

          <div className="grid md:grid-cols-2 gap-6">
            {/* Single prediction form */}
            <div className="card">
              <h2 className="section-title">Single Record Prediction</h2>
              {schemaLoading ? (
                <div className="space-y-3 py-4">
                  <div className="skeleton h-10 rounded-lg" />
                  <div className="skeleton h-10 rounded-lg" />
                  <div className="skeleton h-10 rounded-lg" />
                </div>
              ) : schema ? (
                <form onSubmit={handlePredict}>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 mb-4 max-h-80 overflow-y-auto pr-1">
                    {schema.input_schema?.map(f => {
                      const kind = f.kind || 'text';
                      const kindLabel = KIND_LABELS[kind] || 'Text';
                      const fieldId = `pred-field-${f.column}`;
                      return (
                        <div key={f.column}>
                          <label htmlFor={fieldId} className="label flex items-center justify-between gap-2" title={`${f.column} (${kindLabel})`}>
                            <span className="truncate">{f.column}</span>
                            <span className="text-[10px] font-normal text-slate-400 shrink-0">{kindLabel}</span>
                          </label>
                          {f.input_type === 'select' && f.options?.length > 0 ? (
                            <select
                              id={fieldId}
                              className="select-field"
                              value={formValues[f.column] ?? ''}
                              onChange={e => setFormValues(prev => ({ ...prev, [f.column]: e.target.value }))}
                            >
                              <option value="">— Select (optional / impute) —</option>
                              {f.options.map(opt => (
                                <option key={opt} value={opt}>{opt}</option>
                              ))}
                            </select>
                          ) : f.input_type === 'number' ? (
                            <input
                              id={fieldId}
                              type="number"
                              step={f.step || 'any'}
                              className="input-field"
                              placeholder="Enter number (optional)"
                              value={formValues[f.column] ?? ''}
                              onChange={e => setFormValues(prev => ({ ...prev, [f.column]: e.target.value }))}
                            />
                          ) : (
                            <input
                              id={fieldId}
                              type="text"
                              className="input-field"
                              placeholder={kind === 'date' ? 'YYYY-MM-DD (optional)' : 'Enter value (optional)'}
                              value={formValues[f.column] ?? ''}
                              onChange={e => setFormValues(prev => ({ ...prev, [f.column]: e.target.value }))}
                            />
                          )}
                        </div>
                      );
                    })}
                  </div>
                  <div className="flex gap-2">
                    <button type="submit" disabled={loading} className="btn-primary flex-1 justify-center">
                      {loading
                        ? <><div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin" /> Predicting…</>
                        : <><Zap size={14} /> Predict</>}
                    </button>
                    <button
                      type="button"
                      className="btn-secondary text-xs"
                      onClick={() => {
                        const reset = {};
                        schema.input_schema?.forEach(f => { reset[f.column] = ''; });
                        setFormValues(reset);
                        setPrediction(null);
                        setError(null);
                      }}
                    >
                      Clear
                    </button>
                  </div>

                  {error && <div className="error-box mt-3"><AlertCircle size={13} className="shrink-0" /><span>{error}</span></div>}

                  {prediction && (
                    <div className="mt-4 p-4 bg-blue-50 border border-blue-200 rounded-xl">
                      <div className="flex items-center justify-between gap-2 mb-2">
                        <span className="text-xs font-semibold text-blue-700">
                          {isClassification ? 'Predicted Class' : 'Predicted Numeric Value'}
                        </span>
                        <span className="badge badge-blue text-[10px]">
                          {TASK_LABELS[prediction.task_type] || prediction.task_type}
                        </span>
                      </div>
                      <div className="text-xs text-slate-500 mb-1">
                        Target: <strong>{prediction.target_column || schema.target_column}</strong>
                        {!isClassification && ' (continuous numeric value)'}
                      </div>
                      <div className="text-3xl font-bold text-slate-900 mb-2">
                        {typeof prediction.prediction === 'number'
                          ? prediction.prediction.toLocaleString(undefined, { maximumFractionDigits: 4 })
                          : String(prediction.prediction)}
                      </div>
                      {isClassification && prediction.class_probabilities && (
                        <div className="mt-3">
                          <div className="text-xs text-slate-500 mb-2">Class Probabilities:</div>
                          {Object.entries(prediction.class_probabilities).map(([cls, prob]) => (
                            <div key={cls} className="flex items-center gap-2 mb-1">
                              <span className="text-xs w-24 truncate text-slate-600">{cls}</span>
                              <div className="progress-bar flex-1">
                                <div className="progress-fill" style={{ width: `${prob * 100}%` }} />
                              </div>
                              <span className="text-xs text-slate-500 w-12 text-right">{(prob * 100).toFixed(1)}%</span>
                            </div>
                          ))}
                        </div>
                      )}
                      {prediction.imputed_fields?.length > 0 && (
                        <div className="mt-3 rounded-lg border border-amber-200 bg-amber-50 p-2 text-[11px] text-amber-800">
                          <strong>Imputed fields (fitted training pipeline):</strong>{' '}
                          {prediction.imputed_fields.join(', ')}
                        </div>
                      )}
                      {prediction.warnings?.filter(w => !w.startsWith('Missing values imputed for:')).map((w, i) => (
                        <div key={i} className="warning-box mt-2 text-[10px]"><AlertCircle size={11} />{w}</div>
                      ))}
                    </div>
                  )}
                </form>
              ) : error ? (
                <div className="error-box"><AlertCircle size={13} /><span>{error}</span></div>
              ) : (
                <div className="text-center py-8 text-slate-400 text-sm">Select a model to load input schema.</div>
              )}
            </div>

            {/* Batch CSV prediction */}
            <div className="card">
              <h2 className="section-title">Batch CSV Prediction</h2>
              <div className="info-box mb-4">
                <Info size={13} className="shrink-0 mt-0.5" />
                <span>
                  Upload a CSV containing the required columns below. Extra columns are preserved, and the target column (
                  <code>{schema?.target_column || exp?.target_column}</code>) is ignored if present. Predictions
                  {isClassification ? ' and class probabilities' : ''} are returned as a downloadable CSV.
                </span>
              </div>
              {schema && (
                <div className="mb-4">
                  <div className="text-xs font-semibold text-slate-600 mb-2">Required columns ({schema.input_schema?.length}):</div>
                  <div className="flex flex-wrap gap-1 max-h-32 overflow-y-auto">
                    {schema.input_schema?.map(f => (
                      <code key={f.column} className="text-[10px] bg-slate-100 px-1.5 py-0.5 rounded">{f.column}</code>
                    ))}
                  </div>
                </div>
              )}
              {selectedExpId && (
                <form onSubmit={handleBatchPredict}>
                  <label className="btn-secondary cursor-pointer inline-flex">
                    <Upload size={14} /> Choose CSV File
                    <input
                      type="file"
                      name="file"
                      accept=".csv"
                      className="hidden"
                      onChange={e => {
                        setBatchFile(e.target.files?.[0] || null);
                        setBatchError(null);
                        setBatchSuccess('');
                      }}
                    />
                  </label>
                  {batchFile && <div className="mt-2 text-xs text-slate-500">{batchFile.name}</div>}
                  <button type="submit" disabled={batchLoading || !batchFile || !schema} className="btn-primary mt-3 w-full justify-center">
                    {batchLoading
                      ? <><div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin" /> Predicting…</>
                      : <><Zap size={14} /> Predict & Download CSV</>}
                  </button>
                  {batchSuccess && <div className="success-box mt-3"><CheckCircle size={13} className="shrink-0" /><span>{batchSuccess}</span></div>}
                  {batchError && <div className="error-box mt-3"><AlertCircle size={13} className="shrink-0" /><span>{batchError}</span></div>}
                </form>
              )}
            </div>
          </div>

          {/* Prediction History */}
          <div className="card mt-6">
            <div className="flex items-center justify-between gap-3 mb-4">
              <h2 className="section-title flex items-center gap-2 mb-0">
                <Clock size={16} className="text-blue-500" /> Recent Prediction History
              </h2>
              <div className="flex gap-1">
                <button
                  type="button"
                  onClick={() => setHistoryScope('all')}
                  className={`px-3 py-1 rounded-full text-xs font-medium transition-all ${
                    historyScope === 'all' ? 'bg-blue-600 text-white' : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                  }`}
                >
                  All Models
                </button>
                <button
                  type="button"
                  onClick={() => setHistoryScope('selected')}
                  className={`px-3 py-1 rounded-full text-xs font-medium transition-all ${
                    historyScope === 'selected' ? 'bg-blue-600 text-white' : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                  }`}
                >
                  Selected Model
                </button>
              </div>
            </div>
            {history.length === 0 ? (
              <div className="text-xs text-slate-400 py-4">No saved predictions yet. Run a single or batch prediction above.</div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr>
                      <th className="table-th">Model</th>
                      <th className="table-th">Dataset</th>
                      <th className="table-th">Type</th>
                      <th className="table-th">Prediction</th>
                      <th className="table-th">Input / Details</th>
                      <th className="table-th">Timestamp</th>
                    </tr>
                  </thead>
                  <tbody>
                    {history.map(item => (
                      <tr key={item.id} className="hover:bg-slate-50">
                        <td className="table-td font-medium text-slate-800">{item.model_name}</td>
                        <td className="table-td text-slate-600">{item.dataset_name}</td>
                        <td className="table-td">
                          <span className="badge badge-gray capitalize mr-1">{item.mode}</span>
                          <span className="text-[11px] text-slate-500">
                            {TASK_LABELS[item.task_type] || item.task_type?.replace(/_/g, ' ')}
                          </span>
                        </td>
                        <td className="table-td font-semibold text-slate-800">{item.predicted_value}</td>
                        <td className="table-td font-mono text-slate-500 truncate max-w-xs" title={JSON.stringify(item.input_features || {})}>
                          {JSON.stringify(item.input_features || {})}
                        </td>
                        <td className="table-td text-slate-400 whitespace-nowrap">
                          {item.created_at ? new Date(item.created_at).toLocaleString() : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
