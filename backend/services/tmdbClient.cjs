const TMDB_BASE_URL = 'https://api.themoviedb.org/3';
const TMDB_TIMEOUT_MS = Number(process.env.TMDB_TIMEOUT_MS || 8000);
const TMDB_CACHE_TTL_MS = Number(process.env.TMDB_CACHE_TTL_MS || 300_000);
const TMDB_CACHE_MAX_ENTRIES = 200;

const tmdbCache = new Map();

function getCacheKey(endpoint, params) {
  const sorted = Object.entries(params || {})
    .filter(([, v]) => v !== undefined && v !== null && v !== '')
    .sort(([a], [b]) => a.localeCompare(b));
  return `${endpoint}?${JSON.stringify(sorted)}`;
}

async function fetchTMDB(endpoint, params = {}) {
  const apiKey = (process.env.TMDB_API_KEY || '').trim();
  if (!apiKey) {
    console.error('[TMDB] TMDB_API_KEY is missing in server environment.');
    const err = new Error('TMDB_API_KEY is not configured on the server');
    err.statusCode = 503;
    throw err;
  }

  const cacheKey = getCacheKey(endpoint, params);
  if (TMDB_CACHE_TTL_MS > 0 && process.env.NODE_ENV !== 'test') {
    const cached = tmdbCache.get(cacheKey);
    if (cached && Date.now() - cached.createdAt <= TMDB_CACHE_TTL_MS) {
      return cached.data;
    }
    if (cached) {
      tmdbCache.delete(cacheKey);
    }
  }

  const url = new URL(`${TMDB_BASE_URL}${endpoint}`);
  url.searchParams.set('api_key', apiKey);
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && value !== '') {
      url.searchParams.set(key, String(value));
    }
  }

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), TMDB_TIMEOUT_MS);
  try {
    const response = await fetch(url.toString(), { signal: controller.signal });
    if (!response.ok) {
      const err = new Error(`TMDB API Error: ${response.status}`);
      err.statusCode = response.status;
      console.error(`[TMDB] Upstream ${endpoint} returned HTTP ${response.status}`);
      throw err;
    }
    const data = await response.json();
    if (TMDB_CACHE_TTL_MS > 0 && process.env.NODE_ENV !== 'test') {
      if (tmdbCache.size >= TMDB_CACHE_MAX_ENTRIES) {
        const oldestKey = tmdbCache.keys().next().value;
        if (oldestKey) tmdbCache.delete(oldestKey);
      }
      tmdbCache.set(cacheKey, { createdAt: Date.now(), data });
    }
    return data;
  } catch (err) {
    if (err && err.name === 'AbortError') {
      const timeoutErr = new Error('TMDB upstream request timed out');
      timeoutErr.statusCode = 504;
      console.error(`[TMDB] Timeout requesting ${endpoint}`);
      throw timeoutErr;
    }
    if (!err.statusCode) {
      console.error(`[TMDB] Network error for ${endpoint}: ${err.message}`);
      err.statusCode = 503;
    }
    throw err;
  } finally {
    clearTimeout(timeout);
  }
}

module.exports = {
  fetchTMDB,
  clearTMDBCache: () => tmdbCache.clear(),
};
