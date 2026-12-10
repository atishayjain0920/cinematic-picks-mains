const ML_SERVICE_URL = (process.env.ML_SERVICE_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');
const ML_TIMEOUT_MS = Number(process.env.ML_REQUEST_TIMEOUT_MS || 5000);

class MLServiceError extends Error {
  constructor(message, { statusCode = 502, isUnavailable = false } = {}) {
    super(message);
    this.name = 'MLServiceError';
    this.statusCode = statusCode;
    this.isUnavailable = isUnavailable;
  }
}

async function mlFetch(path, options = {}) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), ML_TIMEOUT_MS);

  const headers = {
    'Content-Type': 'application/json',
    ...(options.headers || {}),
  };

  const internalKey = (process.env.ML_INTERNAL_API_KEY || '').trim();
  if (internalKey) {
    headers['X-Internal-Key'] = internalKey;
  }

  try {
    const response = await fetch(`${ML_SERVICE_URL}${path}`, {
      ...options,
      headers,
      signal: controller.signal,
    });

    const text = await response.text();
    let payload = null;
    try {
      payload = text ? JSON.parse(text) : null;
    } catch {
      payload = null;
    }

    if (!response.ok) {
      const detail = (payload && (payload.detail || payload.message)) || `ML service error (${response.status})`;
      throw new MLServiceError(detail, {
        statusCode: response.status,
        isUnavailable: response.status >= 500,
      });
    }

    if (!payload || typeof payload !== 'object') {
      throw new MLServiceError('Invalid JSON response from ML service', {
        statusCode: 502,
        isUnavailable: true,
      });
    }

    return payload;
  } catch (err) {
    if (err instanceof MLServiceError) {
      throw err;
    }
    if (err && err.name === 'AbortError') {
      throw new MLServiceError('ML service request timed out', {
        statusCode: 504,
        isUnavailable: true,
      });
    }
    throw new MLServiceError('ML service is unavailable', {
      statusCode: 503,
      isUnavailable: true,
    });
  } finally {
    clearTimeout(timeout);
  }
}

async function getRecommendations(params) {
  return mlFetch('/recommend', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

async function submitFeedback(params) {
  return mlFetch('/feedback', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

async function getHealth() {
  return mlFetch('/health', { method: 'GET' });
}

async function invalidateUserCache(userId) {
  return mlFetch(`/cache/invalidate/${encodeURIComponent(userId)}`, { method: 'POST' });
}

module.exports = {
  MLServiceError,
  getRecommendations,
  submitFeedback,
  getHealth,
  invalidateUserCache,
};
