import type { Genre, Movie, MovieDetails, PaginatedMoviesResponse } from "@/types/movie";

export interface UserSettings {
  theme: "dark" | "light";
  autoplayTrailers: boolean;
  language: string;
}

export interface UserProfile {
  id: string;
  name: string;
  email: string;
  settings: UserSettings;
}

export interface UserMediaItem {
  id: string;
  mediaType: "movie" | "tv";
  title: string;
  posterUrl: string | null;
  watchedAt?: string;
}

export interface MLRecommendationResponse {
  strategy: string;
  cached?: boolean;
  latency_ms?: number;
  fallback: boolean;
  source: "ml" | "catalog";
  seedMovie?: { tmdbId: number; title: string } | null;
  recommendations: Movie[];
}

export type FeedbackAction = "like" | "dislike" | "not_interested" | "watched" | "watchlist";

export interface FeedbackResponse {
  status: string;
  deduplicated: boolean;
  mlForwarded?: boolean;
  action?: FeedbackAction;
  movieId?: number;
  message?: string;
}

export function normalizeApiBaseUrl(rawUrl?: string): string {
  const fallback = "http://localhost:4000";
  const cleaned = (rawUrl || fallback).trim().replace(/\/+$/, "");
  return cleaned.replace(/\/api$/i, "");
}

export const API_BASE_URL = normalizeApiBaseUrl(import.meta.env.VITE_API_URL);

function getToken() {
  return localStorage.getItem("movieflix_token");
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const token = getToken();
  const headers = new Headers(options.headers || {});
  headers.set("Content-Type", "application/json");

  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }

  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...options,
    headers,
  });

  if (!response.ok) {
    let message = "Request failed";
    try {
      const errorData = await response.json();
      message = errorData.message || message;
    } catch {
      // ignore parse failure
    }
    throw new Error(message);
  }

  return response.json() as Promise<T>;
}

// --- Auth ---

export async function signUp(name: string, email: string, password: string) {
  return request<{ token: string; user: UserProfile }>("/api/auth/signup", {
    method: "POST",
    body: JSON.stringify({ name, email, password }),
  });
}

export async function signIn(email: string, password: string) {
  return request<{ token: string; user: UserProfile }>("/api/auth/signin", {
    method: "POST",
    body: JSON.stringify({ email, password }),
  });
}

export async function signInWithGoogle(credential: string) {
  return request<{ token: string; user: UserProfile }>("/api/auth/google", {
    method: "POST",
    body: JSON.stringify({ credential }),
  });
}

export async function getMe() {
  return request<UserProfile>("/api/user/me");
}

// --- User Favorites, History & Settings ---

export async function getFavorites() {
  return request<UserMediaItem[]>("/api/user/favorites");
}

export async function addFavorite(item: {
  movieId: string;
  mediaType: "movie" | "tv";
  title: string;
  posterUrl?: string | null;
}) {
  return request<UserMediaItem[]>("/api/user/favorites", {
    method: "POST",
    body: JSON.stringify(item),
  });
}

export async function removeFavorite(movieId: string, mediaType: "movie" | "tv") {
  return request<UserMediaItem[]>(`/api/user/favorites/${mediaType}/${movieId}`, {
    method: "DELETE",
  });
}

export async function getHistory() {
  return request<UserMediaItem[]>("/api/user/history");
}

export async function addHistory(item: {
  movieId: string;
  mediaType: "movie" | "tv";
  title: string;
  posterUrl?: string | null;
}) {
  return request<UserMediaItem[]>("/api/user/history", {
    method: "POST",
    body: JSON.stringify(item),
  });
}

export async function updateSettings(payload: Partial<UserSettings> & { name?: string }) {
  return request<UserProfile>("/api/user/settings", {
    method: "PUT",
    body: JSON.stringify(payload),
  });
}

// --- Provider-Independent MovieFlix Catalog, Details & Search Endpoints ---

export async function getTrendingAll(timeWindow: "day" | "week" = "week") {
  const data = await request<PaginatedMoviesResponse>(`/api/trending?timeWindow=${timeWindow}`);
  return data.results;
}

export async function getTrendingMovies(timeWindow: "day" | "week" = "week") {
  const data = await request<PaginatedMoviesResponse>(`/api/movies/trending?timeWindow=${timeWindow}`);
  return data.results;
}

export async function getPopularMovies() {
  const data = await request<PaginatedMoviesResponse>("/api/movies/popular");
  return data.results;
}

export async function getTopRatedMovies() {
  const data = await request<PaginatedMoviesResponse>("/api/movies/top-rated");
  return data.results;
}

export async function getNowPlayingMovies() {
  const data = await request<PaginatedMoviesResponse>("/api/movies/now-playing");
  return data.results;
}

export async function getUpcomingMovies() {
  const data = await request<PaginatedMoviesResponse>("/api/movies/upcoming");
  return data.results;
}

export async function discoverMovies(genreId: string) {
  const data = await request<PaginatedMoviesResponse>(`/api/movies/discover?genre=${encodeURIComponent(genreId)}&sortBy=popularity.desc`);
  return data.results;
}

export async function getTrendingTV(timeWindow: "day" | "week" = "week") {
  const data = await request<PaginatedMoviesResponse>(`/api/tv/trending?timeWindow=${timeWindow}`);
  return data.results;
}

export async function getPopularTV() {
  const data = await request<PaginatedMoviesResponse>("/api/tv/popular");
  return data.results;
}

export async function getTopRatedTV() {
  const data = await request<PaginatedMoviesResponse>("/api/tv/top-rated");
  return data.results;
}

export async function discoverTV(genreId: string) {
  const data = await request<PaginatedMoviesResponse>(`/api/tv/discover?genre=${encodeURIComponent(genreId)}&sortBy=popularity.desc`);
  return data.results;
}

export async function getMediaDetails(id: string, mediaType: "movie" | "tv" = "movie") {
  const base = mediaType === "tv" ? "/api/tv" : "/api/movies";
  return request<MovieDetails>(`${base}/${encodeURIComponent(id)}`);
}

export async function getSimilarMedia(id: string, mediaType: "movie" | "tv" = "movie") {
  const base = mediaType === "tv" ? "/api/tv" : "/api/movies";
  const data = await request<PaginatedMoviesResponse>(`${base}/${encodeURIComponent(id)}/similar`);
  return data.results;
}

export async function searchCatalog(query: string) {
  if (!query.trim()) return [];
  const data = await request<PaginatedMoviesResponse>(`/api/search?q=${encodeURIComponent(query)}`);
  return data.results;
}

export async function getGenres() {
  const data = await request<{ genres: Genre[] }>("/api/genres");
  return data.genres;
}

// --- ML Recommendation & Feedback Endpoints ---

export async function getForYouRecommendations(topN = 15) {
  return request<MLRecommendationResponse>(`/api/recommendations/for-you?top_n=${topN}`);
}

export async function getBecauseYouWatched(topN = 15) {
  return request<MLRecommendationResponse>(`/api/recommendations/because-you-watched?top_n=${topN}`);
}

export async function getSimilarMLRecommendations(movieId: string, title?: string, topN = 12) {
  const query = new URLSearchParams({ top_n: String(topN) });
  if (title) query.set("title", title);
  return request<MLRecommendationResponse>(`/api/recommendations/similar/${encodeURIComponent(movieId)}?${query.toString()}`);
}

export async function getMLTrending(topN = 15) {
  return request<MLRecommendationResponse>(`/api/recommendations/trending?top_n=${topN}`);
}

export async function getMLPopular(topN = 15) {
  return request<MLRecommendationResponse>(`/api/recommendations/popular?top_n=${topN}`);
}

export async function getColdStartRecommendations(genres: string[], topN = 15) {
  const query = new URLSearchParams({ top_n: String(topN) });
  if (genres.length > 0) query.set("genres", genres.join(","));
  return request<MLRecommendationResponse>(`/api/recommendations/cold-start?${query.toString()}`);
}

export async function submitRecommendationFeedback(payload: {
  movieId: number;
  action: FeedbackAction;
  title?: string;
  posterUrl?: string | null;
  mediaType?: "movie" | "tv";
}) {
  return request<FeedbackResponse>("/api/recommendations/feedback", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
