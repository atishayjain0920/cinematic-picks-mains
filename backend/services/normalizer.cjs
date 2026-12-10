const IMAGE_BASE_URL = 'https://image.tmdb.org/t/p';

const MOVIE_GENRE_MAP = {
  28: 'Action',
  12: 'Adventure',
  16: 'Animation',
  35: 'Comedy',
  80: 'Crime',
  99: 'Documentary',
  18: 'Drama',
  10751: 'Family',
  14: 'Fantasy',
  36: 'History',
  27: 'Horror',
  10402: 'Music',
  9648: 'Mystery',
  10749: 'Romance',
  878: 'Sci-Fi',
  10770: 'TV Movie',
  53: 'Thriller',
  10752: 'War',
  37: 'Western',
  10759: 'Action & Adventure',
  10765: 'Sci-Fi & Fantasy',
};

function buildImageUrl(pathOrUrl, size = 'w500') {
  if (!pathOrUrl) return null;
  const raw = String(pathOrUrl).trim();
  if (!raw) return null;
  if (raw.startsWith('http://') || raw.startsWith('https://')) return raw;
  const normalizedPath = raw.startsWith('/') ? raw : `/${raw}`;
  return `${IMAGE_BASE_URL}/${size}${normalizedPath}`;
}

function resolveGenres(item) {
  if (Array.isArray(item.genres)) {
    return item.genres
      .map((g) => (typeof g === 'string' ? g : g && g.name))
      .filter(Boolean);
  }
  if (typeof item.genres === 'string' && item.genres.trim()) {
    return item.genres.trim().split(/\s+/);
  }
  if (Array.isArray(item.genre_ids)) {
    return item.genre_ids.map((gid) => MOVIE_GENRE_MAP[gid]).filter(Boolean);
  }
  return [];
}

function normalizeCatalogItem(item, forcedMediaType = null) {
  const id = String(item.id ?? item.movie_id ?? '');
  const mediaType = forcedMediaType || (item.media_type === 'tv' ? 'tv' : 'movie');
  const rawRating = item.vote_average !== undefined && item.vote_average !== null ? Number(item.vote_average) : null;
  const releaseYear = item.release_year ? String(item.release_year) : '';
  const releaseDate =
    item.release_date ||
    item.first_air_date ||
    (releaseYear && releaseYear !== '0' ? `${releaseYear}-01-01` : null);

  return {
    id,
    title: item.title || item.name || 'Untitled',
    overview: item.overview || '',
    posterUrl: buildImageUrl(item.poster_path || item.posterPath, 'w500'),
    backdropUrl: buildImageUrl(item.backdrop_path || item.poster_path || item.posterPath, 'original'),
    releaseDate,
    rating: rawRating !== null && Number.isFinite(rawRating) ? rawRating : null,
    genres: resolveGenres(item),
    mediaType,
    popularity: Number(item.popularity || 0),
    mlScore:
      item.hybrid_score ??
      item.collaborative_score ??
      item.similarity_score ??
      item.popularity_score ??
      item.trending_score ??
      item.cold_start_score ??
      null,
  };
}

function normalizeCatalogList(items = [], forcedMediaType = null) {
  const seen = new Set();
  const out = [];
  for (const item of items) {
    const normalized = normalizeCatalogItem(item, forcedMediaType);
    if (!normalized.id || normalized.id === '0' || seen.has(normalized.id)) continue;
    seen.add(normalized.id);
    out.push(normalized);
  }
  return out;
}

function normalizeMovieDetails(details, forcedMediaType = 'movie') {
  const base = normalizeCatalogItem(details, forcedMediaType);
  const trailer =
    details.videos && Array.isArray(details.videos.results)
      ? details.videos.results.find((v) => v.type === 'Trailer' && v.site === 'YouTube')
      : null;

  const cast =
    details.credits && Array.isArray(details.credits.cast)
      ? details.credits.cast.slice(0, 12).map((actor) => ({
          id: String(actor.id),
          name: actor.name || '',
          character: actor.character || '',
          profileUrl: buildImageUrl(actor.profile_path, 'w200'),
        }))
      : [];

  const similar =
    details.similar && Array.isArray(details.similar.results)
      ? normalizeCatalogList(details.similar.results, forcedMediaType)
      : [];

  return {
    ...base,
    runtime: details.runtime || (Array.isArray(details.episode_run_time) ? details.episode_run_time[0] : null) || null,
    tagline: details.tagline || null,
    status: details.status || null,
    trailerUrl: trailer && trailer.key ? `https://www.youtube.com/watch?v=${trailer.key}` : null,
    cast,
    similar,
  };
}

function getGenreCatalog() {
  return [
    { id: '28', name: 'Action' },
    { id: '35', name: 'Comedy' },
    { id: '18', name: 'Drama' },
    { id: '53', name: 'Thriller' },
    { id: '10749', name: 'Romance' },
    { id: '878', name: 'Sci-Fi' },
    { id: '27', name: 'Horror' },
    { id: '16', name: 'Animation' },
    { id: '12', name: 'Adventure' },
    { id: '80', name: 'Crime' },
  ];
}

module.exports = {
  buildImageUrl,
  normalizeCatalogItem,
  normalizeCatalogList,
  normalizeMovieDetails,
  getGenreCatalog,
};
