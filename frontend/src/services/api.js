import axios from 'axios';

const rawApiUrl = (import.meta.env.VITE_API_URL || '').trim().replace(/\/+$/, '');
export const API_BASE = rawApiUrl
  ? (rawApiUrl.endsWith('/api') ? rawApiUrl : `${rawApiUrl}/api`)
  : '/api';

const TOKEN_KEY = 'tabular_session_token';

export function getStoredToken() {
  try {
    return localStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setStoredToken(token) {
  try {
    if (token) {
      localStorage.setItem(TOKEN_KEY, token);
    } else {
      localStorage.removeItem(TOKEN_KEY);
    }
  } catch {
    // ignore storage exceptions
  }
}

export function clearStoredToken() {
  try {
    localStorage.removeItem(TOKEN_KEY);
  } catch {
    // ignore
  }
}

function normalizeErrorMessage(err, responseData) {
  const detail = responseData?.detail;
  let message = typeof detail === 'string'
    ? detail
    : Array.isArray(detail)
      ? detail.map(item => item?.msg || String(item)).join('; ')
      : responseData?.message || err?.message;

  if (err?.code === 'ECONNABORTED' || (message && message.toLowerCase().includes('timeout'))) {
    message = 'Server request timed out. Please try again.';
  } else if (err?.code === 'ERR_NETWORK' || message === 'Network Error') {
    message = 'Server is starting, please wait...';
  }
  return message || 'An unexpected error occurred.';
}

export function isBackendStartingError(err) {
  if (!err) return false;
  if (err.code === 'ERR_NETWORK' || err.code === 'ECONNABORTED') return true;
  const status = err.response?.status;
  if (status === 502 || status === 503 || status === 504) return true;
  const msg = (err.message || '').toLowerCase();
  return !err.response && (msg.includes('network') || msg.includes('starting') || msg.includes('timeout'));
}

export async function retryOnWakeup(
  requestFn,
  { onRetry, isCancelled, maxWaitMs = 90000, intervalMs = 3500 } = {}
) {
  const startedAt = Date.now();
  while (true) {
    try {
      return await requestFn();
    } catch (err) {
      if (isCancelled?.()) {
        throw err;
      }
      if (!isBackendStartingError(err) || Date.now() - startedAt >= maxWaitMs) {
        throw err;
      }
      onRetry?.(err);
      await new Promise((resolve) => setTimeout(resolve, intervalMs));
      if (isCancelled?.()) {
        throw err;
      }
    }
  }
}

const api = axios.create({
  baseURL: API_BASE,
  withCredentials: true,
  timeout: 120000,
});

api.interceptors.request.use((config) => {
  const token = getStoredToken();
  if (token) {
    config.headers = config.headers || {};
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

api.interceptors.response.use(
  (res) => res,
  async (err) => {
    let responseData = err.response?.data;
    if (typeof Blob !== 'undefined' && responseData instanceof Blob) {
      try {
        responseData = JSON.parse(await responseData.text());
      } catch {
        responseData = null;
      }
    }
    const message = normalizeErrorMessage(err, responseData);
    const normalizedError = new Error(message);
    normalizedError.response = err.response ? { ...err.response, data: responseData } : undefined;
    normalizedError.code = err.code;
    if (err.response?.status === 401) {
      const url = err.config?.url || '';
      if (url.includes('/auth/me')) {
        window.dispatchEvent(new CustomEvent('auth:unauthorized'));
      }
    }
    return Promise.reject(normalizedError);
  }
);

// ---- Authentication (120s timeout for cold start) ----
export const authApi = axios.create({
  baseURL: API_BASE,
  withCredentials: true,
  timeout: 120000,
});

authApi.interceptors.request.use((config) => {
  const token = getStoredToken();
  if (token) {
    config.headers = config.headers || {};
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

authApi.interceptors.response.use(
  (res) => res,
  (err) => {
    let responseData = err.response?.data;
    const message = normalizeErrorMessage(err, responseData);
    const normalizedError = new Error(message);
    normalizedError.response = err.response ? { ...err.response, data: responseData } : undefined;
    normalizedError.code = err.code;
    return Promise.reject(normalizedError);
  }
);

export const authLogin = (email, password) =>
  authApi.post('/auth/login', { email, password }, { timeout: 120000 });

export const authRegister = (payload) =>
  authApi.post('/auth/register', payload, { timeout: 120000 });

export const authMe = () =>
  authApi.get('/auth/me', { timeout: 120000 });

export const authLogout = () =>
  authApi.post('/auth/logout', {}, { timeout: 120000 });

// ---- Datasets ----
export const uploadDataset = (file, onProgress) => {
  const form = new FormData();
  form.append('file', file);
  return api.post('/datasets/upload', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress: onProgress ? (progressEvent) => {
      const percentCompleted = progressEvent.total
        ? Math.round((progressEvent.loaded * 100) / progressEvent.total)
        : 0;
      onProgress(percentCompleted);
    } : undefined,
  });
};

export const listDatasets = (params) => api.get('/datasets', { params });
export const renameDataset = (id, name) => api.patch(`/datasets/${id}`, { name });
export const getDatasetDownloadUrl = (id) => {
  const token = getStoredToken();
  return `${API_BASE}/datasets/${id}/download${token ? `?token=${encodeURIComponent(token)}` : ''}`;
};
export const getDatasetPreview = (id, rows = 100) => api.get(`/datasets/${id}/preview?rows=${rows}`);
export const getDatasetProfile = (id) => api.get(`/datasets/${id}/profile`);
export const deleteDataset = (id) => api.delete(`/datasets/${id}`);
export const suggestTask = (id, target) => api.post(`/datasets/${id}/suggest-task`, { target_column: target });
export const getTargetDistribution = (id, target, taskType) =>
  api.get(`/datasets/${id}/target-distribution?target_column=${encodeURIComponent(target)}&task_type=${taskType}`);
export const listSampleDatasets = () => api.get('/datasets/sample/list');
export const loadSampleDataset = (filename) => api.post(`/datasets/sample/load/${filename}`);

// ---- Experiments ----
export const getAvailableModels = () => api.get('/experiments/models/available');
export const createExperiment = (payload) => api.post('/experiments', payload);
export const listExperiments = () => api.get('/experiments');
export const getExperiment = (id) => api.get(`/experiments/${id}`);
export const getExperimentStatus = (id) => api.get(`/experiments/${id}/status`);
export const cancelExperiment = (id) => api.post(`/experiments/${id}/cancel`);
export const getExperimentResults = (id) => api.get(`/experiments/${id}/results`);
export const getExplanations = (id, { refresh = false, nRepeats, maxSamples, signal } = {}) => {
  const params = {};
  if (refresh) params.refresh = true;
  if (nRepeats != null) params.n_repeats = nRepeats;
  if (maxSamples != null) params.max_samples = maxSamples;
  return api.get(`/experiments/${id}/explanations`, {
    params,
    signal,
    timeout: 90000,
  });
};
export const deleteExperiment = (id) => api.delete(`/experiments/${id}`);

// ---- Predictions ----
export const predictSingle = (experimentId, features) =>
  api.post(`/models/${experimentId}/predict-single`, { features });
export const getModelSchema = (experimentId) => api.get(`/models/${experimentId}/schema`);
export const getPredictionHistory = (experimentId) => api.get(`/models/${experimentId}/history`);
export const getAllPredictionHistory = () => api.get('/models/history/all');
export const predictCsv = (experimentId, file) => {
  const form = new FormData();
  form.append('file', file);
  return api.post(`/models/${experimentId}/predict-csv`, form, {
    responseType: 'blob',
  });
};

// ---- Reports ----
export const getReportHtmlUrl = (id) => {
  const token = getStoredToken();
  return `${API_BASE}/reports/${id}/html${token ? `?token=${encodeURIComponent(token)}` : ''}`;
};
export const getReportJsonUrl = (id) => {
  const token = getStoredToken();
  return `${API_BASE}/reports/${id}/json${token ? `?token=${encodeURIComponent(token)}` : ''}`;
};
export const getCompareUrl = (ids) => {
  const token = getStoredToken();
  const tokenPart = token ? `&token=${encodeURIComponent(token)}` : '';
  return `${API_BASE}/reports/compare/csv?ids=${ids.join(',')}${tokenPart}`;
};
export const getModelDownloadUrl = (id) => {
  const token = getStoredToken();
  return `${API_BASE}/models/${id}/download${token ? `?token=${encodeURIComponent(token)}` : ''}`;
};

// ---- Health ----
export const checkHealth = () => api.get('/health', { timeout: 120000 });
export const getCapabilities = (refresh = false) =>
  api.get(`/settings/capabilities${refresh ? '?refresh=true' : ''}`);
export const saveKaggleCredentials = (credentials) => api.post('/settings/kaggle', credentials);
export const testKaggleConnection = () => api.post('/settings/kaggle/test');
export const searchKaggleDatasets = (query) => api.get('/kaggle/search', { params: { q: query } });
export const importKaggleDataset = (payload) => api.post('/kaggle/import', payload);
export const getSynthesisMethods = () => api.get('/datasets/synthesis/methods');
export const synthesizeDataset = (datasetId, payload) => api.post(`/datasets/${datasetId}/synthesize`, payload);
export const getSynthesisStatus = (jobId) => api.get(`/datasets/synthesis/${jobId}/status`);
export const getStorageStats = () => api.get('/settings/storage');
export default api;
