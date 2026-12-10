const test = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const jwt = require('jsonwebtoken');

process.env.NODE_ENV = 'test';
process.env.JWT_SECRET = 'test-jwt-secret-for-integration-suite';
process.env.TMDB_API_KEY = 'test-tmdb-key';

const User = require('../models/User.cjs');
const mlClient = require('../services/mlClient.cjs');
const { app, toNumericMlUserId, mapMlRecommendationsToMovies } = require('../server.cjs');

let server;
let baseUrl;

function createMockUser(overrides = {}) {
  const user = {
    _id: '507f1f77bcf86cd799439011',
    name: 'Test User',
    email: 'test@example.com',
    favorites: [],
    watchHistory: [],
    recommendationFeedback: [],
    settings: { theme: 'dark', autoplayTrailers: true, language: 'en' },
    async save() {
      return this;
    },
    ...overrides,
  };
  return user;
}

async function apiCall(path, { method = 'GET', token = null, body = null } = {}) {
  const headers = { 'Content-Type': 'application/json' };
  if (token) headers.Authorization = `Bearer ${token}`;
  const res = await fetch(`${baseUrl}${path}`, {
    method,
    headers,
    body: body ? JSON.stringify(body) : undefined,
  });
  const json = await res.json();
  return { status: res.status, json };
}

test.before(async () => {
  server = http.createServer(app);
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const addr = server.address();
  baseUrl = `http://127.0.0.1:${addr.port}`;
});

test.after(async () => {
  if (server) {
    await new Promise((resolve) => server.close(resolve));
  }
});

test('toNumericMlUserId is deterministic and mapMlRecommendationsToMovies deduplicates', () => {
  const id1 = toNumericMlUserId('507f1f77bcf86cd799439011');
  const id2 = toNumericMlUserId('507f1f77bcf86cd799439011');
  const idOther = toNumericMlUserId('507f1f77bcf86cd799439012');
  assert.equal(id1, id2);
  assert.notEqual(id1, idOther);
  assert.ok(id1 >= 1_000_000_000);
  assert.ok(idOther >= 1_000_000_000);

  const mapped = mapMlRecommendationsToMovies([
    { movie_id: 27205, title: 'Inception', vote_average: 8.4, release_year: 2010 },
    { movie_id: 27205, title: 'Inception Duplicate', vote_average: 8.4 },
    { movie_id: 157336, title: 'Interstellar', vote_average: 8.6 },
  ]);
  assert.equal(mapped.length, 2);
  assert.equal(mapped[0].id, '27205');
  assert.equal(mapped[0].releaseDate, '2010-01-01');
  assert.equal(mapped[0].mediaType, 'movie');
});

test('for-you routes unauthenticated -> cold_start, sparse -> sparse_user, active -> hybrid, and blocks user_id spoofing', async () => {
  const origFindById = User.findById;
  const origGetRecs = mlClient.getRecommendations;

  const calls = [];
  mlClient.getRecommendations = async (params) => {
    calls.push(params);
    return {
      strategy: params.strategy,
      cached: false,
      latency_ms: 4.2,
      recommendations: [{ movie_id: 157336, title: 'Interstellar', vote_average: 8.6 }],
    };
  };

  try {
    // 1. Unauthenticated guest -> cold_start
    const guest = await apiCall('/api/recommendations/for-you?top_n=5');
    assert.equal(guest.status, 200);
    assert.equal(guest.json.strategy, 'cold_start');

    // 2. Spoofed user_id -> 403
    const spoofed = await apiCall('/api/recommendations/for-you?user_id=999');
    assert.equal(spoofed.status, 403);

    // 3. Sparse authenticated user (2 liked movies) -> sparse_user
    const token = jwt.sign({ userId: '507f1f77bcf86cd799439011' }, process.env.JWT_SECRET);
    User.findById = () => ({
      select: async () =>
        createMockUser({
          favorites: [
            { tmdbId: 101, mediaType: 'movie', title: 'Movie 1' },
            { tmdbId: 102, mediaType: 'movie', title: 'Movie 2' },
          ],
        }),
    });
    const sparse = await apiCall('/api/recommendations/for-you?top_n=5', { token });
    assert.equal(sparse.status, 200);
    assert.equal(sparse.json.strategy, 'sparse_user');
    assert.deepEqual(calls.at(-1).liked_movie_ids, [101, 102]);

    // 4. Active authenticated user (5+ movies) -> hybrid with exclude_movie_ids
    User.findById = () => ({
      select: async () =>
        createMockUser({
          watchHistory: [
            { tmdbId: 27205, mediaType: 'movie', title: 'Inception' },
            { tmdbId: 155, mediaType: 'movie', title: 'The Dark Knight' },
            { tmdbId: 603, mediaType: 'movie', title: 'The Matrix' },
            { tmdbId: 11, mediaType: 'movie', title: 'Star Wars' },
            { tmdbId: 238, mediaType: 'movie', title: 'The Godfather' },
          ],
        }),
    });
    const active = await apiCall('/api/recommendations/for-you?top_n=5', { token });
    assert.equal(active.status, 200);
    assert.equal(active.json.strategy, 'hybrid');
    assert.equal(calls.at(-1).movie_id, 27205);
    assert.ok(calls.at(-1).exclude_movie_ids.includes(27205));
  } finally {
    User.findById = origFindById;
    mlClient.getRecommendations = origGetRecs;
  }
});

test('feedback endpoint requires auth, blocks user_id spoofing, persists, deduplicates, and forwards to ML', async () => {
  const origFindById = User.findById;
  const origSubmit = mlClient.submitFeedback;
  const mockUser = createMockUser();
  const forwarded = [];

  User.findById = async () => mockUser;
  mlClient.submitFeedback = async (payload) => {
    forwarded.push(payload);
    return { status: 'success' };
  };

  try {
    // Unauthenticated -> 401
    const unauth = await apiCall('/api/recommendations/feedback', {
      method: 'POST',
      body: { movieId: 27205, action: 'like' },
    });
    assert.equal(unauth.status, 401);

    const token = jwt.sign({ userId: mockUser._id }, process.env.JWT_SECRET);

    // Spoofed user_id -> 403
    const spoof = await apiCall('/api/recommendations/feedback', {
      method: 'POST',
      token,
      body: { user_id: 1, movieId: 27205, action: 'like' },
    });
    assert.equal(spoof.status, 403);

    // Invalid action -> 400
    const badAction = await apiCall('/api/recommendations/feedback', {
      method: 'POST',
      token,
      body: { movieId: 27205, action: 'unknown' },
    });
    assert.equal(badAction.status, 400);

    // Valid like -> 201
    const ok = await apiCall('/api/recommendations/feedback', {
      method: 'POST',
      token,
      body: { movieId: 27205, action: 'like', title: 'Inception' },
    });
    assert.equal(ok.status, 201);
    assert.equal(ok.json.deduplicated, false);
    assert.equal(ok.json.mlForwarded, true);
    assert.equal(forwarded.length, 1);

    // Duplicate like -> 200 deduplicated
    const dup = await apiCall('/api/recommendations/feedback', {
      method: 'POST',
      token,
      body: { movieId: 27205, action: 'like', title: 'Inception' },
    });
    assert.equal(dup.status, 200);
    assert.equal(dup.json.deduplicated, true);
    assert.equal(forwarded.length, 1);

    // Watchlist updates favorites
    const wl = await apiCall('/api/recommendations/feedback', {
      method: 'POST',
      token,
      body: { movieId: 157336, action: 'watchlist', title: 'Interstellar' },
    });
    assert.equal(wl.status, 201);
    assert.equal(mockUser.favorites.length, 1);
    assert.equal(mockUser.favorites[0].tmdbId, 157336);
  } finally {
    User.findById = origFindById;
    mlClient.submitFeedback = origSubmit;
  }
});

test('recommendations fall back to TMDB when ML service is unavailable', async () => {
  const origGetRecs = mlClient.getRecommendations;
  const origFetch = global.fetch;

  mlClient.getRecommendations = async () => {
    throw new mlClient.MLServiceError('ML service is unavailable', {
      statusCode: 503,
      isUnavailable: true,
    });
  };
  global.fetch = async (url, opts) => {
    if (String(url).includes('api.themoviedb.org')) {
      return {
        ok: true,
        status: 200,
        json: async () => ({ results: [{ id: 550, title: 'Fight Club', vote_average: 8.4 }] }),
      };
    }
    return origFetch(url, opts);
  };

  try {
    const res = await apiCall('/api/recommendations/popular?top_n=3');
    assert.equal(res.status, 200);
    assert.equal(res.json.fallback, true);
    assert.equal(res.json.source, 'catalog');
    assert.equal(res.json.recommendations[0].title, 'Fight Club');
  } finally {
    mlClient.getRecommendations = origGetRecs;
    global.fetch = origFetch;
  }
});

test('failure scenarios: invalid JWT returns 401, protected because-you-watched blocks guests, and ML+TMDB down returns 503', async () => {
  const origGetRecs = mlClient.getRecommendations;
  const origFetch = global.fetch;

  mlClient.getRecommendations = async () => {
    throw new mlClient.MLServiceError('ML down', { statusCode: 503, isUnavailable: true });
  };
  global.fetch = async (url, opts) => {
    if (String(url).includes('api.themoviedb.org')) {
      return { ok: false, status: 503, json: async () => ({}) };
    }
    return origFetch(url, opts);
  };

  try {
    const badJwt = await apiCall('/api/recommendations/for-you', { token: 'invalid.jwt.token' });
    assert.equal(badJwt.status, 401);

    const guestByw = await apiCall('/api/recommendations/because-you-watched');
    assert.equal(guestByw.status, 401);

    const bothDown = await apiCall('/api/recommendations/popular?top_n=3');
    assert.equal(bothDown.status, 503);
  } finally {
    mlClient.getRecommendations = origGetRecs;
    global.fetch = origFetch;
  }
});
