import React, { useState, useEffect, useRef, useMemo } from 'react';
import { useNavigate } from 'react-router-dom';
import { useApp } from '../contexts/AppContext';
import { getDatasetProfile, suggestTask, getTargetDistribution, listDatasets, retryOnWakeup } from '../services/api';
import { Settings2, AlertCircle, CheckCircle, AlertTriangle, Info, ArrowRight } from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts';
import HelpTooltip from '../components/HelpTooltip';

const TASK_LABELS = {
  binary_classification: 'Binary Classification',
  multiclass_classification: 'Multiclass Classification',
  regression: 'Regression',
  time_series: 'Time-Series Forecasting',
};

export default function Preprocessing() {
  const navigate = useNavigate();
  const {
    selectedDataset, setSelectedDataset,
    targetColumn, setTargetColumn,
    taskType, setTaskType,
    targetConfirmed, setTargetConfirmed,
    targetMeta, setTargetMeta,
    preprocessingConfig, setPreprocessingConfig,
  } = useApp();
  const [datasets, setDatasets] = useState([]);
  const [profile, setProfile] = useState(null);
  const [targetSuggestion, setTargetSuggestion] = useState(null);
  const [targetDist, setTargetDist] = useState(null);
  const [loadingSuggest, setLoadingSuggest] = useState(false);
  const [error, setError] = useState(null);
  const [datasetsLoading, setDatasetsLoading] = useState(true);
  const [profileLoading, setProfileLoading] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const suggestRequestIdRef = useRef(0);
  const manualTaskRef = useRef(false);

  const confirmed = targetConfirmed;
  const setConfirmed = setTargetConfirmed;

  useEffect(() => {
    let cancelled = false;
    retryOnWakeup(() => listDatasets(), { isCancelled: () => cancelled })
      .then(r => { if (!cancelled) setDatasets(r.data); })
      .catch(e => { if (!cancelled) setError(e.message); })
      .finally(() => { if (!cancelled) setDatasetsLoading(false); });
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    if (!selectedDataset?.id) return;
    let cancelled = false;
    setError(null);
    setProfile(null);
    setProfileLoading(true);
    retryOnWakeup(() => getDatasetProfile(selectedDataset.id), { isCancelled: () => cancelled })
      .then(r => { if (!cancelled) setProfile(r.data); })
      .catch(e => { if (!cancelled) setError(e.message); })
      .finally(() => { if (!cancelled) setProfileLoading(false); });
    return () => { cancelled = true; };
  }, [selectedDataset?.id]);

  // Restore target distribution chart if user returns to Preprocessing with a confirmed target
  useEffect(() => {
    if (!selectedDataset?.id || !targetColumn || !taskType || !confirmed) return;
    let cancelled = false;
    getTargetDistribution(selectedDataset.id, targetColumn, taskType)
      .then(r => { if (!cancelled) setTargetDist(r.data); })
      .catch(() => {});
    return () => { cancelled = true; };
  }, [selectedDataset?.id, targetColumn, taskType, confirmed]);

  const availableColumns = useMemo(() => {
    if (profile?.columns?.length) return profile.columns;
    return (selectedDataset?.columns || []).map(name => ({ name, inferred_type: 'column' }));
  }, [profile, selectedDataset]);

  const activeTargetColInfo = useMemo(
    () => availableColumns.find(c => c.name === targetColumn) || null,
    [availableColumns, targetColumn]
  );

  const detectedClassCount = useMemo(() => {
    if (targetSuggestion?.n_unique != null) return targetSuggestion.n_unique;
    if (targetDist?.n_classes != null) return targetDist.n_classes;
    if (targetMeta?.column === targetColumn && targetMeta?.n_unique != null) return targetMeta.n_unique;
    if (activeTargetColInfo?.unique_count != null) return activeTargetColInfo.unique_count;
    return null;
  }, [targetSuggestion, targetDist, targetMeta, targetColumn, activeTargetColInfo]);

  const detectedClassNames = useMemo(() => {
    if (targetDist?.class_names?.length) return targetDist.class_names;
    if (targetSuggestion?.class_names?.length) return targetSuggestion.class_names;
    if (targetMeta?.column === targetColumn && targetMeta?.class_names?.length) return targetMeta.class_names;
    return [];
  }, [targetDist, targetSuggestion, targetMeta, targetColumn]);

  const taskMismatchError = useMemo(() => {
    if (!targetColumn || !taskType) return '';
    if (taskType === 'binary_classification' && detectedClassCount != null && detectedClassCount !== 2) {
      return `Binary classification requires exactly 2 target classes, but '${targetColumn}' has ${detectedClassCount} unique classes. Select Multiclass Classification or choose a 2-class target column.`;
    }
    if (taskType === 'multiclass_classification' && detectedClassCount != null && (detectedClassCount < 2 || detectedClassCount > 50)) {
      return `Multiclass classification requires between 2 and 50 classes, but '${targetColumn}' has ${detectedClassCount} unique classes.`;
    }
    return '';
  }, [targetColumn, taskType, detectedClassCount]);

  // Keep targetMeta synced when profile enriches column stats
  useEffect(() => {
    if (!targetColumn || !activeTargetColInfo || activeTargetColInfo.unique_count == null) return;
    setTargetMeta((prev) => ({
      ...(prev?.column === targetColumn ? prev : {}),
      column: targetColumn,
      n_unique: prev?.column === targetColumn && prev?.n_unique != null ? prev.n_unique : activeTargetColInfo.unique_count,
      inferred_type: activeTargetColInfo.inferred_type,
      class_names: prev?.column === targetColumn ? (prev.class_names || []) : [],
    }));
  }, [targetColumn, activeTargetColInfo, setTargetMeta]);

  const handleTargetChange = async (col) => {
    const reqId = ++suggestRequestIdRef.current;
    manualTaskRef.current = false;
    setTargetColumn(col || null);
    setConfirmed(false);
    setTargetSuggestion(null);
    setTargetDist(null);
    setError(null);
    if (!col || !selectedDataset) {
      setTaskType(null);
      setTargetMeta(null);
      return;
    }
    const existsInDataset = availableColumns.some(c => c.name === col);
    if (!existsInDataset) {
      setError(`Column '${col}' does not exist in dataset '${selectedDataset.name}'.`);
      return;
    }
    setLoadingSuggest(true);
    try {
      const r = await suggestTask(selectedDataset.id, col);
      if (suggestRequestIdRef.current !== reqId) return;
      setTargetSuggestion(r.data);
      setTargetMeta({
        column: col,
        n_unique: r.data.n_unique,
        class_names: r.data.class_names || [],
        dtype: r.data.dtype,
      });
      // Do not silently override if the user manually picked a task type while loading
      if (!manualTaskRef.current) {
        setTaskType(r.data.suggestion);
      }
    } catch (e) {
      if (suggestRequestIdRef.current === reqId) {
        setError(e.message);
      }
    } finally {
      if (suggestRequestIdRef.current === reqId) {
        setLoadingSuggest(false);
      }
    }
  };

  const handleTaskTypeChange = (nextTask) => {
    manualTaskRef.current = true;
    setTaskType(nextTask || null);
    setConfirmed(false);
    setTargetDist(null);
    setError(null);
  };

  const handleConfirm = async () => {
    if (!selectedDataset || !targetColumn || !taskType) return;
    if (!availableColumns.some(c => c.name === targetColumn)) {
      setError(`Target column '${targetColumn}' was not found in the selected dataset.`);
      return;
    }
    if (taskMismatchError) {
      setError(taskMismatchError);
      return;
    }
    if (taskType === 'time_series' && !cfg.time_series_date_column) {
      setError('Choose a date column for time-series forecasting.');
      return;
    }
    setError(null);
    setConfirming(true);
    try {
      const r = await getTargetDistribution(selectedDataset.id, targetColumn, taskType);
      setTargetDist(r.data);
      if (r.data?.n_classes != null) {
        setTargetMeta((prev) => ({
          ...(prev || {}),
          column: targetColumn,
          n_unique: r.data.n_classes,
          class_names: r.data.class_names || prev?.class_names || [],
        }));
      }
      setConfirmed(true);
    } catch (e) {
      setConfirmed(false);
      setError(e.message);
    } finally {
      setConfirming(false);
    }
  };

  const cfg = preprocessingConfig;
  const setCfg = (key, val) => setPreprocessingConfig(prev => ({ ...prev, [key]: val }));

  if (!selectedDataset) {
    return (
      <div>
        <div className="flex items-center gap-2"><h1 className="page-title">Preprocessing</h1><HelpTooltip text="Choose the prediction target, review detected column types, and configure feature preparation." /></div>
        <div className="card">
          <h2 className="section-title">Select a Dataset First</h2>
          {datasetsLoading && <div className="skeleton h-12 rounded-lg" />}
          {error && <div className="error-box mb-3"><AlertCircle size={14} />{error}</div>}
          <div className="space-y-2">
            {datasets.map(d => (
              <div key={d.id} onClick={() => setSelectedDataset(d)}
                className="flex items-center justify-between p-3 rounded-lg border border-slate-200 hover:border-blue-300 cursor-pointer transition-all">
                <div><div className="font-medium text-sm">{d.name}</div><div className="text-xs text-slate-400">{d.row_count?.toLocaleString()} rows</div></div>
                <span className="badge badge-blue">Select</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div>
      <div className="flex items-center gap-2"><h1 className="page-title">Preprocessing Configuration</h1><HelpTooltip text="Choose the prediction target, review detected column types, and configure feature preparation." /></div>
      <p className="page-sub">Configure target selection, feature engineering, and data splits.</p>

      <div className="info-box mb-6">
        <Info size={14} className="shrink-0 mt-0.5" />
        <span>All preprocessing transformations (imputation, scaling, encoding) are fit <strong>only on training data</strong> and applied to the test set, preventing data leakage. Time-Series Forecasting uses chronological splits and lag features.</span>
      </div>
      {profileLoading && <div className="card mb-4"><div className="skeleton h-24 rounded-lg" /></div>}
      {error && !profileLoading && <div className="error-box mb-4"><AlertCircle size={14} />{error}</div>}

      {/* Dataset selector */}
      <div className="card mb-4">
        <label className="label">Dataset</label>
        <select className="select-field max-w-sm" value={selectedDataset.id}
          onChange={e => setSelectedDataset(datasets.find(d => d.id === e.target.value))}>
          {datasets.map(d => <option key={d.id} value={d.id}>{d.name} ({d.row_count?.toLocaleString()} rows)</option>)}
        </select>
      </div>

      {/* Target selection */}
      {(profile || availableColumns.length > 0) && (
        <div className="card mb-4">
          <h2 className="section-title">1. Target Column Selection</h2>
          <div className="grid md:grid-cols-2 gap-4">
            <div>
              <label className="label">Target Column ({availableColumns.length} columns available)</label>
              <select className="select-field" value={targetColumn || ''} onChange={e => handleTargetChange(e.target.value)}>
                <option value="">— Select target column —</option>
                {availableColumns.map(c => (
                  <option key={c.name} value={c.name}>
                    {c.name}{c.inferred_type ? ` (${c.inferred_type})` : ''}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="label">Task Type</label>
              <select className="select-field" value={taskType || ''} onChange={e => handleTaskTypeChange(e.target.value)} disabled={!targetColumn}>
                <option value="">— Auto-detected —</option>
                {Object.entries(TASK_LABELS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
              </select>
            </div>
          </div>

          {targetColumn && detectedClassCount != null && (
            <div className="mt-3 flex flex-wrap items-center gap-2 text-xs text-slate-600">
              <span className="badge badge-blue">
                {detectedClassCount} unique target value{detectedClassCount === 1 ? '' : 's'}
              </span>
              {detectedClassNames.length > 0 && detectedClassNames.length <= 10 && (
                <span className="text-slate-500">
                  Classes: <strong>{detectedClassNames.join(', ')}</strong>
                </span>
              )}
            </div>
          )}

          {taskMismatchError && (
            <div className="error-box mt-3">
              <AlertCircle size={14} className="shrink-0" />
              <span>{taskMismatchError}</span>
            </div>
          )}

          {loadingSuggest && <div className="text-sm text-blue-600 mt-3">Analyzing target…</div>}

          {targetSuggestion && !loadingSuggest && (
            <div className="mt-3 p-3 bg-blue-50 rounded-lg border border-blue-200">
              <div className="text-xs font-semibold text-blue-800 mb-1">Auto-suggestion: {TASK_LABELS[targetSuggestion.suggestion]}</div>
              <div className="text-xs text-blue-700">{targetSuggestion.rationale}</div>
              {targetSuggestion.warnings?.map((w, i) => (
                <div key={i} className="warning-box mt-2"><AlertTriangle size={12} />{w}</div>
              ))}
            </div>
          )}

          {targetColumn && taskType && !confirmed && (
            <button onClick={handleConfirm} disabled={confirming || Boolean(taskMismatchError)} className="btn-primary mt-4 disabled:opacity-50">
              <CheckCircle size={14} /> {confirming ? 'Confirming…' : 'Confirm Target & Task'}
            </button>
          )}
          {confirmed && (
            <div className="success-box mt-4 flex items-center justify-between gap-3 flex-wrap">
              <div className="flex items-center gap-2">
                <CheckCircle size={14} />
                <span>Target confirmed: <strong>{targetColumn}</strong> for <strong>{TASK_LABELS[taskType]}</strong></span>
              </div>
              <button type="button" onClick={() => navigate('/model-lab')} className="btn-primary text-xs px-3 py-1.5">
                Proceed to Model Lab <ArrowRight size={13} />
              </button>
            </div>
          )}
          {taskType === 'time_series' && (
            <div className="mt-4 grid md:grid-cols-3 gap-3 rounded-lg border border-blue-100 bg-blue-50/50 p-3">
              <div>
                <label className="label">Date Column</label>
                <select className="select-field" value={cfg.time_series_date_column || ''}
                  onChange={e => setCfg('time_series_date_column', e.target.value)}>
                  <option value="">— Choose date column —</option>
                  {availableColumns.map(column => <option key={column.name} value={column.name}>{column.name}</option>)}
                </select>
              </div>
              <div>
                <label className="label">Lags (comma-separated)</label>
                <input className="input-field" defaultValue={(cfg.time_series_lags || [1, 7, 14]).join(', ')}
                  onBlur={e => {
                    const lags = e.target.value.split(',').map(value => Number(value.trim())).filter(value => Number.isInteger(value) && value > 0);
                    setCfg('time_series_lags', lags);
                  }} />
              </div>
              <div>
                <label className="label">Rolling Windows</label>
                <input className="input-field" defaultValue={(cfg.time_series_rolling_windows || [3, 7]).join(', ')}
                  onBlur={e => {
                    const windows = e.target.value.split(',').map(value => Number(value.trim())).filter(value => Number.isInteger(value) && value > 1);
                    setCfg('time_series_rolling_windows', windows);
                  }} />
              </div>
              <p className="md:col-span-3 text-xs text-slate-500">
                Forecasting requires ascending dates. The split and cross-validation preserve chronology; rows missing lag features are removed.
              </p>
            </div>
          )}
        </div>
      )}

      {/* Target distribution */}
      {targetDist && (
        <div className="card mb-4">
          <h2 className="section-title">Target Distribution</h2>
          {targetDist.type === 'categorical' ? (
            <ResponsiveContainer width="100%" height={200}>
              <BarChart data={targetDist.counts?.slice(0, 15)}>
                <XAxis dataKey="label" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="count" fill="#3b82f6" radius={[4,4,0,0]} />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <div>
              <div className="flex gap-6 text-sm mb-3">
                <span className="text-slate-500">Mean: <strong>{targetDist.mean}</strong></span>
                <span className="text-slate-500">Std: <strong>{targetDist.std}</strong></span>
              </div>
              <ResponsiveContainer width="100%" height={180}>
                <BarChart data={targetDist.histogram?.edges?.slice(0,-1).map((e, i) => ({
                  x: e.toFixed(2), count: targetDist.histogram.counts[i]
                }))}>
                  <XAxis dataKey="x" tick={{ fontSize: 9 }} interval="preserveStartEnd" />
                  <YAxis tick={{ fontSize: 9 }} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#8b5cf6" radius={[2,2,0,0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      )}

      {/* Preprocessing options */}
      <div className="card mb-4">
        <h2 className="section-title">2. Feature Preprocessing</h2>
        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-4">
          <div>
            <label className="label">Numeric Imputation</label>
            <select className="select-field" value={cfg.numeric_imputer} onChange={e => setCfg('numeric_imputer', e.target.value)}>
              <option value="median">Median (recommended)</option>
              <option value="mean">Mean</option>
            </select>
          </div>
          <div>
            <label className="label">Numeric Scaling</label>
            <select className="select-field" value={cfg.numeric_scaler} onChange={e => setCfg('numeric_scaler', e.target.value)}>
              <option value="standard">Standard Scaler (Z-score)</option>
              <option value="robust">Robust Scaler (IQR)</option>
              <option value="none">None</option>
            </select>
          </div>
          <div>
            <label className="label">Categorical Encoding</label>
            <select className="select-field" value={cfg.categorical_encoding} onChange={e => setCfg('categorical_encoding', e.target.value)}>
              <option value="onehot">One-Hot Encoding</option>
              <option value="ordinal">Ordinal Encoding</option>
            </select>
          </div>
          <div>
            <label className="label">Categorical Imputation</label>
            <select className="select-field" value={cfg.categorical_imputer} onChange={e => setCfg('categorical_imputer', e.target.value)}>
              <option value="most_frequent">Most Frequent</option>
              <option value="constant">Constant (missing)</option>
            </select>
          </div>
        </div>
      </div>

      {/* Split config */}
      <div className="card mb-4">
        <h2 className="section-title">3. Train/Test Split</h2>
        <div className="grid md:grid-cols-3 gap-4">
          <div>
            <label className="label">Test Size</label>
            <select className="select-field" value={cfg.test_size} onChange={e => setCfg('test_size', parseFloat(e.target.value))}>
              <option value={0.1}>10%</option>
              <option value={0.15}>15%</option>
              <option value={0.2}>20% (default)</option>
              <option value={0.25}>25%</option>
              <option value={0.3}>30%</option>
            </select>
          </div>
          <div>
            <label className="label">Random Seed</label>
            <input type="number" className="input-field" value={cfg.random_seed}
              onChange={e => setCfg('random_seed', parseInt(e.target.value))} />
          </div>
          <div className="flex flex-col justify-end">
            <label className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" checked={cfg.drop_identifiers} onChange={e => setCfg('drop_identifiers', e.target.checked)} className="rounded" />
              <span className="text-sm text-slate-700">Drop likely identifier columns</span>
            </label>
            <label className="flex items-center gap-2 cursor-pointer mt-2">
              <input type="checkbox" checked={cfg.handle_constant} onChange={e => setCfg('handle_constant', e.target.checked)} className="rounded" />
              <span className="text-sm text-slate-700">Drop constant columns</span>
            </label>
          </div>
        </div>
      </div>

      {confirmed && (
        <div className="success-box flex items-center justify-between gap-3 flex-wrap">
          <div className="flex items-center gap-2">
            <CheckCircle size={14} />
            <span>Preprocessing configured. Proceed to <strong>Model Lab</strong> to train models.</span>
          </div>
          <button type="button" onClick={() => navigate('/model-lab')} className="btn-primary text-xs px-3 py-1.5">
            Open Model Lab <ArrowRight size={13} />
          </button>
        </div>
      )}
    </div>
  );
}
