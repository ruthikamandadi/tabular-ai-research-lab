import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react';

const AppContext = createContext(null);

const STORAGE_KEY = 'tabular_lab_workspace_state';
const DEFAULT_PREPROCESSING_CONFIG = {
  numeric_imputer: 'median',
  numeric_scaler: 'standard',
  categorical_imputer: 'most_frequent',
  categorical_encoding: 'onehot',
  test_size: 0.2,
  random_seed: 42,
  drop_identifiers: true,
  exclude_columns: [],
  identifier_columns: [],
  handle_constant: true,
  time_series_date_column: '',
  time_series_lags: [1, 7, 14],
  time_series_rolling_windows: [3, 7],
};

function loadInitialWorkspace() {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

export function AppProvider({ children }) {
  const initialRef = useRef(loadInitialWorkspace());
  const initial = initialRef.current || {};

  const [selectedDataset, setSelectedDatasetState] = useState(initial.selectedDataset || null);
  const [targetColumn, setTargetColumn] = useState(initial.targetColumn || null);
  const [taskType, setTaskType] = useState(initial.taskType || null);
  const [targetConfirmed, setTargetConfirmed] = useState(Boolean(initial.targetConfirmed));
  const [targetMeta, setTargetMeta] = useState(initial.targetMeta || null);
  const [preprocessingConfig, setPreprocessingConfig] = useState({
    ...DEFAULT_PREPROCESSING_CONFIG,
    ...(initial.preprocessingConfig || {}),
  });
  const [savedDatasetConfigs, setSavedDatasetConfigs] = useState(initial.savedDatasetConfigs || {});
  const [selectedExperiments, setSelectedExperiments] = useState([]);

  const selectedDatasetIdRef = useRef(initial.selectedDataset?.id || null);
  const savedConfigsRef = useRef(savedDatasetConfigs);
  savedConfigsRef.current = savedDatasetConfigs;

  const setSelectedDataset = useCallback((datasetOrUpdater) => {
    setSelectedDatasetState((prev) => {
      const next = typeof datasetOrUpdater === 'function' ? datasetOrUpdater(prev) : datasetOrUpdater;
      const prevId = selectedDatasetIdRef.current;
      const nextId = next?.id || null;
      selectedDatasetIdRef.current = nextId;

      if (nextId !== prevId) {
        const saved = nextId ? savedConfigsRef.current[nextId] : null;
        if (saved) {
          setTargetColumn(saved.targetColumn || null);
          setTaskType(saved.taskType || null);
          setTargetConfirmed(Boolean(saved.targetConfirmed));
          setTargetMeta(saved.targetMeta || null);
          setPreprocessingConfig({
            ...DEFAULT_PREPROCESSING_CONFIG,
            ...(saved.preprocessingConfig || {}),
          });
        } else {
          setTargetColumn(null);
          setTaskType(null);
          setTargetConfirmed(false);
          setTargetMeta(null);
          setPreprocessingConfig({ ...DEFAULT_PREPROCESSING_CONFIG });
        }
      }
      return next;
    });
  }, []);

  // Keep per-dataset configuration synced whenever user edits target/task/preprocessing
  useEffect(() => {
    const dsId = selectedDataset?.id;
    if (!dsId) return;
    setSavedDatasetConfigs((prev) => ({
      ...prev,
      [dsId]: {
        targetColumn,
        taskType,
        targetConfirmed,
        targetMeta,
        preprocessingConfig,
      },
    }));
  }, [selectedDataset?.id, targetColumn, taskType, targetConfirmed, targetMeta, preprocessingConfig]);

  // Persist workspace across navigation and page refreshes within the browser session
  useEffect(() => {
    try {
      sessionStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          selectedDataset,
          targetColumn,
          taskType,
          targetConfirmed,
          targetMeta,
          preprocessingConfig,
          savedDatasetConfigs,
        })
      );
    } catch {
      // ignore storage quota/privacy mode errors
    }
  }, [selectedDataset, targetColumn, taskType, targetConfirmed, targetMeta, preprocessingConfig, savedDatasetConfigs]);

  const value = {
    selectedDataset,
    setSelectedDataset,
    targetColumn,
    setTargetColumn,
    taskType,
    setTaskType,
    targetConfirmed,
    setTargetConfirmed,
    targetMeta,
    setTargetMeta,
    preprocessingConfig,
    setPreprocessingConfig,
    selectedExperiments,
    setSelectedExperiments,
  };

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}

export const useApp = () => {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error('useApp must be inside AppProvider');
  return ctx;
};
