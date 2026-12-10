const dns = require("node:dns");

// Work around the default DNS resolver refusing MongoDB SRV queries.
dns.setServers(["8.8.8.8", "1.1.1.1"]);




const express = require('express');
const mongoose = require('mongoose');
const cors = require('cors');
const bcrypt = require('bcryptjs');
const jwt = require('jsonwebtoken');
const crypto = require('crypto');
require('dotenv').config();

const User = require('./models/User.cjs');
const auth = require('./middleware/auth');
const { optionalAuth, getJwtSecret } = require('./middleware/auth');
const mlClient = require('./services/mlClient.cjs');
const { fetchTMDB } = require('./services/tmdbClient.cjs');
const {
  buildImageUrl,
  normalizeCatalogList,
  normalizeMovieDetails,
  getGenreCatalog,
} = require('./services/normalizer.cjs');

const app = express();
const PORT = process.env.PORT || 4000;

const DEFAULT_ORIGINS = [
  'http://localhost:8080',
  'http://127.0.0.1:8080',
  'http://localhost:5173',
  'http://127.0.0.1:5173',
];
const allowedOrigins = (process.env.CORS_ORIGINS || '')
  .split(',')
  .map((o) => o.trim())
  .filter(Boolean);
const corsOrigins = allowedOrigins.length > 0 ? allowedOrigins : DEFAULT_ORIGINS;

app.use(
  cors({
    origin(origin, callback) {
      if (!origin || corsOrigins.includes(origin)) {
        return callback(null, true);
      }
      return callback(new Error('Not allowed by CORS'));
    },
    credentials: true,
  })
);
app.use(express.json({ limit: '1mb' }));

// Safe request logger (never logs Authorization, passwords, tokens, or API keys)
app.use((req, res, next) => {
  const start = Date.now();
  res.on('finish', () => {
    if (process.env.NODE_ENV !== 'test') {
      const durationMs = Date.now() - start;
      console.log(`[${new Date().toISOString()}] ${req.method} ${req.path} -> ${res.statusCode} (${durationMs}ms)`);
    }
  });
  next();
});

// Simple sliding-window in-memory rate limiter
const rateBuckets = new Map();
const RATE_WINDOW_MS = Number(process.env.RATE_LIMIT_WINDOW_MS || 60_000);
const RATE_MAX_REQUESTS = Number(process.env.RATE_LIMIT_MAX_REQUESTS || 240);

function rateLimiter(req, res, next) {
  if (process.env.NODE_ENV === 'test') return next();
  const key = req.ip || 'unknown';
  const now = Date.now();
  const entry = rateBuckets.get(key) || { count: 0, resetAt: now + RATE_WINDOW_MS };
  if (now > entry.resetAt) {
    entry.count = 0;
    entry.resetAt = now + RATE_WINDOW_MS;
  }
  entry.count += 1;
  rateBuckets.set(key, entry);
  if (entry.count > RATE_MAX_REQUESTS) {
    return res.status(429).json({ message: 'Too many requests, please try again later.' });
  }
  return next();
}

app.use('/api', rateLimiter);

app.get('/api/health', async (_, res) => {
  let mlStatus = { status: 'unavailable' };
  try {
    mlStatus = await mlClient.getHealth();
  } catch {
    mlStatus = { status: 'unavailable' };
  }
  res.json({ ok: true, ml: mlStatus });
});

function signToken(userId) {
  return jwt.sign({ userId }, getJwtSecret(), { expiresIn: '7d' });
}

const ML_USER_ID_OFFSET = 1_000_000_000;

function toNumericMlUserId(mongoUserId) {
  const hash = crypto.createHash('sha256').update(String(mongoUserId)).digest();
  // 48-bit unsigned hash + offset (>= 1_000_000_000) so MongoDB users never collide with MovieLens 1..283228
  const raw48 = Number(hash.readBigUInt64BE(0) & 0xffffffffffffn);
  return ML_USER_ID_OFFSET + raw48;
}

function mapMlRecommendationsToMovies(recommendations = []) {
  return normalizeCatalogList(recommendations, 'movie');
}

function parseTopN(raw, defaultValue = 12) {
  if (raw === undefined) return defaultValue;
  const parsed = Number(raw);
  if (!Number.isInteger(parsed) || parsed < 1 || parsed > 50) {
    return null;
  }
  return parsed;
}

async function getUserInteractionContext(userId) {
  if (!userId) return null;
  const user = await User.findById(userId).select('favorites watchHistory recommendationFeedback');
  if (!user) return null;

  const likedIds = [];
  const dislikedIds = new Set();
  const seenIds = new Set();

  for (const fb of user.recommendationFeedback || []) {
    const id = Number(fb.tmdbId);
    if (!Number.isFinite(id) || id <= 0) continue;
    if (fb.action === 'like' || fb.action === 'watchlist') {
      likedIds.push(id);
    } else if (fb.action === 'dislike' || fb.action === 'not_interested') {
      dislikedIds.add(id);
      seenIds.add(id);
    } else if (fb.action === 'watched') {
      seenIds.add(id);
    }
  }

  for (const fav of user.favorites || []) {
    if (fav.mediaType === 'movie' && fav.tmdbId) {
      likedIds.push(Number(fav.tmdbId));
      seenIds.add(Number(fav.tmdbId));
    }
  }

  for (const item of user.watchHistory || []) {
    if (item.mediaType === 'movie' && item.tmdbId) {
      seenIds.add(Number(item.tmdbId));
      if (!dislikedIds.has(Number(item.tmdbId))) {
        likedIds.push(Number(item.tmdbId));
      }
    }
  }

  const uniqueLiked = Array.from(new Set(likedIds)).filter((id) => !dislikedIds.has(id));
  const latestWatch = (user.watchHistory || []).find((item) => item.mediaType === 'movie' && item.tmdbId);
  const latestFav = (user.favorites || []).find((item) => item.mediaType === 'movie' && item.tmdbId);
  const seedItem = latestWatch || latestFav || null;

  return {
    mlUserId: toNumericMlUserId(user._id),
    likedIds: uniqueLiked,
    excludeIds: Array.from(seenIds),
    seedMovie: seedItem
      ? { tmdbId: Number(seedItem.tmdbId), title: seedItem.title }
      : null,
  };
}

async function verifyGoogleCredential(credential) {
  if (!credential) {
    throw new Error('Google credential is required');
  }

  const response = await fetch(
    `https://oauth2.googleapis.com/tokeninfo?id_token=${encodeURIComponent(credential)}`
  );

  if (!response.ok) {
    throw new Error('Invalid Google credential');
  }

  const profile = await response.json();
  const googleClientId = process.env.GOOGLE_CLIENT_ID || process.env.VITE_GOOGLE_CLIENT_ID;

  if (googleClientId && profile.aud !== googleClientId) {
    throw new Error('Google credential audience does not match this app');
  }

  if (profile.email_verified !== 'true' && profile.email_verified !== true) {
    throw new Error('Google email is not verified');
  }

  return profile;
}

function tokenExpiresAt() {
  return new Date(Date.now() + 7 * 24 * 60 * 60 * 1000);
}

async function saveAuthEvent(user, action, token, req) {
  user.authEvents.unshift({
    action,
    token,
    tokenExpiresAt: tokenExpiresAt(),
    userAgent: req.get('user-agent') || null,
    ipAddress: req.ip || null,
  });

  user.authEvents = user.authEvents.slice(0, 50);

  if (action === 'signin' || action === 'google') {
    user.lastLoginAt = new Date();
  }

  await user.save();
}

function userPayload(user) {
  return {
    id: user._id,
    name: user.name,
    email: user.email,
    settings: user.settings,
  };
}

// --- Auth Routes ---
app.post('/api/auth/signup', async (req, res) => {
  try {
    const { name, email, password } = req.body;

    if (!name || !email || !password) {
      return res.status(400).json({ message: 'name, email and password are required' });
    }

    if (password.length < 6) {
      return res.status(400).json({ message: 'password must be at least 6 characters' });
    }

    const existingUser = await User.findOne({ email: email.toLowerCase() });
    if (existingUser) {
      return res.status(409).json({ message: 'user already exists' });
    }

    const passwordHash = await bcrypt.hash(password, 10);
    const user = await User.create({ name, email, passwordHash });
    const token = signToken(user._id.toString());
    await saveAuthEvent(user, 'signup', token, req);

    return res.status(201).json({
      token,
      user: userPayload(user),
    });
  } catch (error) {
    return res.status(500).json({ message: 'failed to signup', error: error.message });
  }
});

app.post('/api/auth/signin', async (req, res) => {
  try {
    const { email, password } = req.body;

    if (!email || !password) {
      return res.status(400).json({ message: 'email and password are required' });
    }

    const user = await User.findOne({ email: email.toLowerCase() });
    if (!user) {
      return res.status(401).json({ message: 'invalid credentials' });
    }

    if (!user.passwordHash) {
      return res.status(401).json({ message: 'please sign in with Google' });
    }

    const ok = await bcrypt.compare(password, user.passwordHash);
    if (!ok) {
      return res.status(401).json({ message: 'invalid credentials' });
    }

    const token = signToken(user._id.toString());
    await saveAuthEvent(user, 'signin', token, req);

    return res.json({
      token,
      user: userPayload(user),
    });
  } catch (error) {
    return res.status(500).json({ message: 'failed to signin', error: error.message });
  }
});

app.post('/api/auth/google', async (req, res) => {
  try {
    const profile = await verifyGoogleCredential(req.body.credential);
    const email = profile.email.toLowerCase();

    let user = await User.findOne({
      $or: [{ googleId: profile.sub }, { email }],
    });

    if (!user) {
      user = await User.create({
        name: profile.name || email.split('@')[0],
        email,
        authProvider: 'google',
        googleId: profile.sub,
        avatarUrl: profile.picture || null,
        emailVerified: true,
      });
    } else {
      user.name = user.name || profile.name || email.split('@')[0];
      user.googleId = user.googleId || profile.sub;
      user.avatarUrl = profile.picture || user.avatarUrl;
      user.emailVerified = true;
      if (!user.passwordHash) {
        user.authProvider = 'google';
      }
    }

    const token = signToken(user._id.toString());
    await saveAuthEvent(user, 'google', token, req);

    return res.json({
      token,
      user: userPayload(user),
    });
  } catch (error) {
    return res.status(401).json({ message: error.message || 'failed to sign in with Google' });
  }
});

// --- User Profile, Favorites, History, Settings ---
app.get('/api/user/me', auth, async (req, res) => {
  const user = await User.findById(req.userId);
  if (!user) return res.status(404).json({ message: 'User not found' });
  return res.json(userPayload(user));
});

function formatUserMediaItems(items = []) {
  return items.map((item) => ({
    id: String(item.tmdbId),
    mediaType: item.mediaType || 'movie',
    title: item.title,
    posterUrl: buildImageUrl(item.posterPath, 'w500'),
    watchedAt: item.watchedAt || undefined,
  }));
}

app.get('/api/user/favorites', auth, async (req, res) => {
  const user = await User.findById(req.userId).select('favorites');
  if (!user) return res.status(404).json({ message: 'User not found' });
  return res.json(formatUserMediaItems(user.favorites || []));
});

app.post('/api/user/favorites', auth, async (req, res) => {
  const rawId = req.body.movieId ?? req.body.tmdbId;
  const numericId = Number(rawId);
  const { mediaType = 'movie', title } = req.body;
  const posterPath = req.body.posterUrl || req.body.posterPath || null;
  if (!Number.isInteger(numericId) || numericId <= 0 || !title) {
    return res.status(400).json({ message: 'movieId and title are required' });
  }

  const user = await User.findById(req.userId);
  if (!user) return res.status(404).json({ message: 'User not found' });

  const exists = user.favorites.some((f) => f.tmdbId === numericId && f.mediaType === mediaType);
  if (!exists) {
    user.favorites.unshift({ tmdbId: numericId, mediaType, title, posterPath });
  }

  await user.save();
  try {
    await mlClient.invalidateUserCache(toNumericMlUserId(user._id));
  } catch {
    // non-blocking cache invalidation
  }
  return res.status(201).json(formatUserMediaItems(user.favorites));
});

app.delete('/api/user/favorites/:mediaType/:movieId', auth, async (req, res) => {
  const { movieId, mediaType } = req.params;
  const user = await User.findById(req.userId);
  if (!user) return res.status(404).json({ message: 'User not found' });

  user.favorites = user.favorites.filter(
    (f) => !(f.tmdbId === Number(movieId) && f.mediaType === mediaType)
  );

  await user.save();
  try {
    await mlClient.invalidateUserCache(toNumericMlUserId(user._id));
  } catch {
    // non-blocking cache invalidation
  }
  return res.json(formatUserMediaItems(user.favorites));
});

app.get('/api/user/history', auth, async (req, res) => {
  const user = await User.findById(req.userId).select('watchHistory');
  if (!user) return res.status(404).json({ message: 'User not found' });
  return res.json(formatUserMediaItems(user.watchHistory || []));
});

app.post('/api/user/history', auth, async (req, res) => {
  const rawId = req.body.movieId ?? req.body.tmdbId;
  const numericId = Number(rawId);
  const { mediaType = 'movie', title } = req.body;
  const posterPath = req.body.posterUrl || req.body.posterPath || null;
  if (!Number.isInteger(numericId) || numericId <= 0 || !title) {
    return res.status(400).json({ message: 'movieId and title are required' });
  }

  const user = await User.findById(req.userId);
  if (!user) return res.status(404).json({ message: 'User not found' });

  user.watchHistory = user.watchHistory.filter(
    (item) => !(item.tmdbId === numericId && item.mediaType === mediaType)
  );

  user.watchHistory.unshift({ tmdbId: numericId, mediaType, title, posterPath, watchedAt: new Date() });
  user.watchHistory = user.watchHistory.slice(0, 100);

  await user.save();
  try {
    await mlClient.invalidateUserCache(toNumericMlUserId(user._id));
  } catch {
    // non-blocking cache invalidation
  }
  return res.status(201).json(formatUserMediaItems(user.watchHistory));
});

app.put('/api/user/settings', auth, async (req, res) => {
  const { theme, autoplayTrailers, language, name } = req.body;

  const user = await User.findById(req.userId);
  if (!user) return res.status(404).json({ message: 'User not found' });

  if (typeof name === 'string' && name.trim()) {
    user.name = name.trim();
  }

  user.settings = {
    ...user.settings,
    ...(theme ? { theme } : {}),
    ...(typeof autoplayTrailers === 'boolean' ? { autoplayTrailers } : {}),
    ...(language ? { language } : {}),
  };

  await user.save();
  return res.json(userPayload(user));
});

// --- ML Recommendation Routes ---
app.get('/api/recommendations/for-you', optionalAuth, async (req, res) => {
  // Never trust client-supplied user_id
  if (req.query.user_id || req.query.userId) {
    return res.status(403).json({ message: 'Client-supplied user_id is forbidden' });
  }
  const topN = parseTopN(req.query.top_n, 12);
  if (!topN) {
    return res.status(400).json({ message: 'top_n must be an integer between 1 and 50' });
  }

  try {
    const ctx = await getUserInteractionContext(req.userId);
    let mlPayload;
    if (!ctx || ctx.likedIds.length === 0) {
      mlPayload = { strategy: 'cold_start', top_n: topN };
    } else if (ctx.likedIds.length < 5 || !ctx.seedMovie) {
      mlPayload = {
        strategy: 'sparse_user',
        user_id: ctx.mlUserId,
        liked_movie_ids: ctx.likedIds,
        exclude_movie_ids: ctx.excludeIds,
        top_n: topN,
      };
    } else {
      mlPayload = {
        strategy: 'hybrid',
        movie_id: ctx.seedMovie.tmdbId,
        movie_name: ctx.seedMovie.title,
        user_id: ctx.mlUserId,
        exclude_movie_ids: ctx.excludeIds,
        top_n: topN,
      };
    }

    const mlRes = await mlClient.getRecommendations(mlPayload);
    return res.json({
      strategy: mlRes.strategy,
      cached: Boolean(mlRes.cached),
      latency_ms: mlRes.latency_ms,
      fallback: false,
      source: 'ml',
      recommendations: mapMlRecommendationsToMovies(mlRes.recommendations),
    });
  } catch (err) {
    if (err instanceof mlClient.MLServiceError && !err.isUnavailable) {
      return res.status(err.statusCode).json({ message: err.message });
    }
    try {
      const tmdb = await fetchTMDB('/movie/top_rated');
      return res.json({
        strategy: 'catalog_fallback',
        cached: false,
        fallback: true,
        source: 'catalog',
        recommendations: normalizeCatalogList(tmdb.results || [], 'movie').slice(0, topN),
      });
    } catch {
      return res.status(503).json({ message: 'Recommendation service unavailable' });
    }
  }
});

app.get('/api/recommendations/because-you-watched', auth, async (req, res) => {
  const topN = parseTopN(req.query.top_n, 12);
  if (!topN) {
    return res.status(400).json({ message: 'top_n must be an integer between 1 and 50' });
  }

  const ctx = await getUserInteractionContext(req.userId);
  if (!ctx || !ctx.seedMovie) {
    return res.json({
      strategy: 'hybrid',
      seedMovie: null,
      fallback: false,
      source: 'ml',
      recommendations: [],
    });
  }

  try {
    const mlRes = await mlClient.getRecommendations({
      strategy: 'hybrid',
      movie_id: ctx.seedMovie.tmdbId,
      movie_name: ctx.seedMovie.title,
      user_id: ctx.mlUserId,
      exclude_movie_ids: ctx.excludeIds,
      top_n: topN,
    });
    return res.json({
      strategy: mlRes.strategy,
      seedMovie: ctx.seedMovie,
      cached: Boolean(mlRes.cached),
      latency_ms: mlRes.latency_ms,
      fallback: false,
      source: 'ml',
      recommendations: mapMlRecommendationsToMovies(mlRes.recommendations),
    });
  } catch (err) {
    if (err instanceof mlClient.MLServiceError && !err.isUnavailable) {
      return res.status(err.statusCode).json({ message: err.message });
    }
    try {
      const tmdb = await fetchTMDB(`/movie/${ctx.seedMovie.tmdbId}/recommendations`);
      return res.json({
        strategy: 'catalog_fallback',
        seedMovie: ctx.seedMovie,
        fallback: true,
        source: 'catalog',
        recommendations: normalizeCatalogList(tmdb.results || [], 'movie').slice(0, topN),
      });
    } catch {
      return res.status(503).json({ message: 'Recommendation service unavailable' });
    }
  }
});

app.get('/api/recommendations/similar/:tmdbId', optionalAuth, async (req, res) => {
  const tmdbId = Number(req.params.tmdbId);
  if (!Number.isInteger(tmdbId) || tmdbId <= 0) {
    return res.status(400).json({ message: 'tmdbId must be a positive integer' });
  }
  const topN = parseTopN(req.query.top_n, 12);
  if (!topN) {
    return res.status(400).json({ message: 'top_n must be an integer between 1 and 50' });
  }

  const ctx = await getUserInteractionContext(req.userId);
  try {
    const mlRes = await mlClient.getRecommendations({
      strategy: req.query.strategy === 'hybrid' ? 'hybrid' : 'content',
      movie_id: tmdbId,
      movie_name: typeof req.query.title === 'string' ? req.query.title : '',
      user_id: ctx ? ctx.mlUserId : undefined,
      exclude_movie_ids: ctx ? ctx.excludeIds : undefined,
      top_n: topN,
    });
    return res.json({
      strategy: mlRes.strategy,
      cached: Boolean(mlRes.cached),
      latency_ms: mlRes.latency_ms,
      fallback: false,
      source: 'ml',
      recommendations: mapMlRecommendationsToMovies(mlRes.recommendations),
    });
  } catch (err) {
    // Fall back to TMDB if ML is unavailable OR if the TMDB movie is outside the offline ML catalog
    if (err instanceof mlClient.MLServiceError && !err.isUnavailable && err.statusCode !== 400) {
      return res.status(err.statusCode).json({ message: err.message });
    }
    try {
      const tmdb = await fetchTMDB(`/movie/${tmdbId}/recommendations`);
      return res.json({
        strategy: 'catalog_fallback',
        fallback: true,
        source: 'catalog',
        recommendations: normalizeCatalogList(tmdb.results || [], 'movie').slice(0, topN),
      });
    } catch {
      return res.status(503).json({ message: 'Recommendation service unavailable' });
    }
  }
});

app.get('/api/recommendations/trending', optionalAuth, async (req, res) => {
  const topN = parseTopN(req.query.top_n, 15);
  if (!topN) {
    return res.status(400).json({ message: 'top_n must be an integer between 1 and 50' });
  }
  try {
    const mlRes = await mlClient.getRecommendations({ strategy: 'trending', top_n: topN });
    return res.json({
      strategy: mlRes.strategy,
      cached: Boolean(mlRes.cached),
      latency_ms: mlRes.latency_ms,
      fallback: false,
      source: 'ml',
      recommendations: mapMlRecommendationsToMovies(mlRes.recommendations),
    });
  } catch (err) {
    if (err instanceof mlClient.MLServiceError && !err.isUnavailable) {
      return res.status(err.statusCode).json({ message: err.message });
    }
    try {
      const tmdb = await fetchTMDB('/trending/movie/week');
      return res.json({
        strategy: 'catalog_fallback',
        fallback: true,
        source: 'catalog',
        recommendations: normalizeCatalogList(tmdb.results || [], 'movie').slice(0, topN),
      });
    } catch {
      return res.status(503).json({ message: 'Recommendation service unavailable' });
    }
  }
});

app.get('/api/recommendations/popular', optionalAuth, async (req, res) => {
  const topN = parseTopN(req.query.top_n, 15);
  if (!topN) {
    return res.status(400).json({ message: 'top_n must be an integer between 1 and 50' });
  }
  try {
    const mlRes = await mlClient.getRecommendations({ strategy: 'popular', top_n: topN });
    return res.json({
      strategy: mlRes.strategy,
      cached: Boolean(mlRes.cached),
      latency_ms: mlRes.latency_ms,
      fallback: false,
      source: 'ml',
      recommendations: mapMlRecommendationsToMovies(mlRes.recommendations),
    });
  } catch (err) {
    if (err instanceof mlClient.MLServiceError && !err.isUnavailable) {
      return res.status(err.statusCode).json({ message: err.message });
    }
    try {
      const tmdb = await fetchTMDB('/movie/popular');
      return res.json({
        strategy: 'catalog_fallback',
        fallback: true,
        source: 'catalog',
        recommendations: normalizeCatalogList(tmdb.results || [], 'movie').slice(0, topN),
      });
    } catch {
      return res.status(503).json({ message: 'Recommendation service unavailable' });
    }
  }
});

app.get('/api/recommendations/cold-start', optionalAuth, async (req, res) => {
  const topN = parseTopN(req.query.top_n, 12);
  if (!topN) {
    return res.status(400).json({ message: 'top_n must be an integer between 1 and 50' });
  }
  const genresParam = typeof req.query.genres === 'string' ? req.query.genres : '';
  const preferredGenres = genresParam
    .split(',')
    .map((g) => g.trim())
    .filter(Boolean);

  try {
    const mlRes = await mlClient.getRecommendations({
      strategy: 'cold_start',
      preferred_genres: preferredGenres.length > 0 ? preferredGenres : undefined,
      top_n: topN,
    });
    return res.json({
      strategy: mlRes.strategy,
      cached: Boolean(mlRes.cached),
      latency_ms: mlRes.latency_ms,
      fallback: false,
      source: 'ml',
      recommendations: mapMlRecommendationsToMovies(mlRes.recommendations),
    });
  } catch (err) {
    if (err instanceof mlClient.MLServiceError && !err.isUnavailable) {
      return res.status(err.statusCode).json({ message: err.message });
    }
    try {
      const tmdb = await fetchTMDB('/movie/top_rated');
      return res.json({
        strategy: 'catalog_fallback',
        fallback: true,
        source: 'catalog',
        recommendations: normalizeCatalogList(tmdb.results || [], 'movie').slice(0, topN),
      });
    } catch {
      return res.status(503).json({ message: 'Recommendation service unavailable' });
    }
  }
});

const FEEDBACK_ACTION_MAP = {
  like: { event_type: 'rating', payload: { rating: 5.0, action: 'like' } },
  dislike: { event_type: 'rating', payload: { rating: 1.0, action: 'dislike' } },
  not_interested: { event_type: 'dismiss', payload: { action: 'not_interested' } },
  watched: { event_type: 'view', payload: { action: 'watched' } },
  watchlist: { event_type: 'click', payload: { action: 'watchlist' } },
};

app.post('/api/recommendations/feedback', auth, async (req, res) => {
  // Never trust browser-supplied user_id
  if (req.body.user_id !== undefined || req.body.userId !== undefined) {
    return res.status(403).json({ message: 'Client-supplied user_id is forbidden' });
  }

  const { movieId, action, title = 'Untitled', mediaType = 'movie' } = req.body;
  const posterPath = req.body.posterUrl || req.body.posterPath || null;
  const numericMovieId = Number(movieId);
  if (!Number.isInteger(numericMovieId) || numericMovieId <= 0) {
    return res.status(400).json({ message: 'movieId must be a positive integer' });
  }

  const normalizedAction = typeof action === 'string' ? action.trim().toLowerCase() : '';
  const mapped = FEEDBACK_ACTION_MAP[normalizedAction];
  if (!mapped) {
    return res.status(400).json({
      message: `Invalid feedback action. Allowed: ${Object.keys(FEEDBACK_ACTION_MAP).join(', ')}`,
    });
  }

  const user = await User.findById(req.userId);
  if (!user) return res.status(404).json({ message: 'User not found' });

  const alreadyRecorded = (user.recommendationFeedback || []).some(
    (fb) => fb.tmdbId === numericMovieId && fb.action === normalizedAction
  );
  if (alreadyRecorded) {
    return res.status(200).json({
      status: 'duplicate',
      message: 'Feedback already recorded',
      deduplicated: true,
    });
  }

  user.recommendationFeedback.unshift({
    tmdbId: numericMovieId,
    action: normalizedAction,
    mlEventType: mapped.event_type,
  });
  user.recommendationFeedback = user.recommendationFeedback.slice(0, 500);

  if (normalizedAction === 'watchlist') {
    const inFavs = user.favorites.some((f) => f.tmdbId === numericMovieId && f.mediaType === mediaType);
    if (!inFavs) {
      user.favorites.unshift({ tmdbId: numericMovieId, mediaType, title, posterPath });
    }
  } else if (normalizedAction === 'watched') {
    user.watchHistory = user.watchHistory.filter(
      (item) => !(item.tmdbId === numericMovieId && item.mediaType === mediaType)
    );
    user.watchHistory.unshift({ tmdbId: numericMovieId, mediaType, title, posterPath, watchedAt: new Date() });
    user.watchHistory = user.watchHistory.slice(0, 100);
  }

  await user.save();

  let mlForwarded = false;
  try {
    await mlClient.submitFeedback({
      user_id: toNumericMlUserId(user._id),
      movie_id: numericMovieId,
      event_type: mapped.event_type,
      payload: mapped.payload,
    });
    mlForwarded = true;
  } catch (err) {
    if (err instanceof mlClient.MLServiceError && !err.isUnavailable) {
      return res.status(err.statusCode).json({ message: err.message });
    }
  }

  return res.status(201).json({
    status: 'success',
    deduplicated: false,
    mlForwarded,
    action: normalizedAction,
    movieId: numericMovieId,
  });
});

// --- Provider-Independent MovieFlix Catalog, Details, Search & Genre Routes ---
app.get('/api/trending', async (req, res) => {
  try {
    const timeWindow = req.query.timeWindow === 'day' ? 'day' : 'week';
    const data = await fetchTMDB(`/trending/all/${timeWindow}`);
    return res.json({ results: normalizeCatalogList(data.results || []) });
  } catch (err) {
    return res.status(err.statusCode || 502).json({ message: err.message });
  }
});

app.get('/api/movies/trending', async (req, res) => {
  try {
    const timeWindow = req.query.timeWindow === 'day' ? 'day' : 'week';
    const data = await fetchTMDB(`/trending/movie/${timeWindow}`);
    return res.json({ results: normalizeCatalogList(data.results || [], 'movie') });
  } catch (err) {
    return res.status(err.statusCode || 502).json({ message: err.message });
  }
});

app.get('/api/movies/popular', async (_, res) => {
  try {
    const data = await fetchTMDB('/movie/popular');
    return res.json({ results: normalizeCatalogList(data.results || [], 'movie') });
  } catch (err) {
    return res.status(err.statusCode || 502).json({ message: err.message });
  }
});

app.get('/api/movies/top-rated', async (_, res) => {
  try {
    const data = await fetchTMDB('/movie/top_rated');
    return res.json({ results: normalizeCatalogList(data.results || [], 'movie') });
  } catch (err) {
    return res.status(err.statusCode || 502).json({ message: err.message });
  }
});

app.get('/api/movies/now-playing', async (_, res) => {
  try {
    const data = await fetchTMDB('/movie/now_playing');
    return res.json({ results: normalizeCatalogList(data.results || [], 'movie') });
  } catch (err) {
    return res.status(err.statusCode || 502).json({ message: err.message });
  }
});

app.get('/api/movies/upcoming', async (_, res) => {
  try {
    const data = await fetchTMDB('/movie/upcoming');
    return res.json({ results: normalizeCatalogList(data.results || [], 'movie') });
  } catch (err) {
    return res.status(err.statusCode || 502).json({ message: err.message });
  }
});

app.get('/api/movies/discover', async (req, res) => {
  try {
    const data = await fetchTMDB('/discover/movie', {
      with_genres: req.query.genre || req.query.with_genres,
      sort_by: req.query.sortBy || req.query.sort_by || 'popularity.desc',
    });
    return res.json({ results: normalizeCatalogList(data.results || [], 'movie') });
  } catch (err) {
    return res.status(err.statusCode || 502).json({ message: err.message });
  }
});

app.get('/api/movies/:id/similar', async (req, res) => {
  try {
    const data = await fetchTMDB(`/movie/${req.params.id}/similar`);
    return res.json({ results: normalizeCatalogList(data.results || [], 'movie') });
  } catch (err) {
    return res.status(err.statusCode || 502).json({ message: err.message });
  }
});

app.get('/api/movies/:id', async (req, res) => {
  try {
    const data = await fetchTMDB(`/movie/${req.params.id}`, {
      append_to_response: 'videos,credits,similar',
    });
    return res.json(normalizeMovieDetails(data, 'movie'));
  } catch (err) {
    return res.status(err.statusCode || 502).json({ message: err.message });
  }
});

app.get('/api/tv/trending', async (req, res) => {
  try {
    const timeWindow = req.query.timeWindow === 'day' ? 'day' : 'week';
    const data = await fetchTMDB(`/trending/tv/${timeWindow}`);
    return res.json({ results: normalizeCatalogList(data.results || [], 'tv') });
  } catch (err) {
    return res.status(err.statusCode || 502).json({ message: err.message });
  }
});

app.get('/api/tv/popular', async (_, res) => {
  try {
    const data = await fetchTMDB('/tv/popular');
    return res.json({ results: normalizeCatalogList(data.results || [], 'tv') });
  } catch (err) {
    return res.status(err.statusCode || 502).json({ message: err.message });
  }
});

app.get('/api/tv/top-rated', async (_, res) => {
  try {
    const data = await fetchTMDB('/tv/top_rated');
    return res.json({ results: normalizeCatalogList(data.results || [], 'tv') });
  } catch (err) {
    return res.status(err.statusCode || 502).json({ message: err.message });
  }
});

app.get('/api/tv/discover', async (req, res) => {
  try {
    const data = await fetchTMDB('/discover/tv', {
      with_genres: req.query.genre || req.query.with_genres,
      sort_by: req.query.sortBy || req.query.sort_by || 'popularity.desc',
    });
    return res.json({ results: normalizeCatalogList(data.results || [], 'tv') });
  } catch (err) {
    return res.status(err.statusCode || 502).json({ message: err.message });
  }
});

app.get('/api/tv/:id/similar', async (req, res) => {
  try {
    const data = await fetchTMDB(`/tv/${req.params.id}/similar`);
    return res.json({ results: normalizeCatalogList(data.results || [], 'tv') });
  } catch (err) {
    return res.status(err.statusCode || 502).json({ message: err.message });
  }
});

app.get('/api/tv/:id', async (req, res) => {
  try {
    const data = await fetchTMDB(`/tv/${req.params.id}`, {
      append_to_response: 'videos,credits,similar',
    });
    return res.json(normalizeMovieDetails(data, 'tv'));
  } catch (err) {
    return res.status(err.statusCode || 502).json({ message: err.message });
  }
});

app.get('/api/search', async (req, res) => {
  try {
    const query = typeof req.query.q === 'string' ? req.query.q : typeof req.query.query === 'string' ? req.query.query : '';
    if (!query.trim()) return res.json({ results: [] });
    const data = await fetchTMDB('/search/multi', { query });
    const filtered = (data.results || []).filter((item) => item.media_type === 'movie' || item.media_type === 'tv');
    return res.json({ results: normalizeCatalogList(filtered) });
  } catch (err) {
    return res.status(err.statusCode || 502).json({ message: err.message });
  }
});

app.get('/api/genres', (_, res) => {
  return res.json({ genres: getGenreCatalog() });
});

async function ensureMongoSrvDns(mongoUri) {
  if (!mongoUri.startsWith('mongodb+srv://')) return;
  try {
    const host = new URL(mongoUri.replace('mongodb+srv://', 'https://')).hostname;
    await dns.promises.resolveSrv(`_mongodb._tcp.${host}`);
  } catch (err) {
    if (err && (err.code === 'ECONNREFUSED' || err.code === 'ETIMEOUT' || err.code === 'ENOTFOUND')) {
      console.warn(`[DNS] Default SRV lookup failed (${err.code}); falling back to public DNS for MongoDB SRV.`);
      dns.setServers(['8.8.8.8', '1.1.1.1']);
    }
  }
}

async function start() {
  try {
    const mongoUri = process.env.MONGO_URI || 'mongodb://127.0.0.1:27017/cinematic-picks';
    await ensureMongoSrvDns(mongoUri);
    await mongoose.connect(mongoUri);
    app.listen(PORT, () => {
      console.log(`API running on http://localhost:${PORT}`);
    });
  } catch (error) {
    console.error('Failed to start backend:', error.message);
    process.exit(1);
  }
}

if (require.main === module) {
  start();
}

module.exports = {
  app,
  start,
  toNumericMlUserId,
  mapMlRecommendationsToMovies,
};
