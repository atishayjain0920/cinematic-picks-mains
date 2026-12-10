import { useQuery } from "@tanstack/react-query";
import {
  UserMediaItem,
  discoverMovies,
  discoverTV,
  getFavorites,
  getHistory,
  getMediaDetails,
  getNowPlayingMovies,
  getPopularMovies,
  getPopularTV,
  getSimilarMedia,
  getTopRatedMovies,
  getTopRatedTV,
  getTrendingAll,
  getTrendingMovies,
  getTrendingTV,
  getUpcomingMovies,
  searchCatalog,
} from "@/lib/api";
import type { Movie, MovieDetails } from "@/types/movie";

export function useTrending(
  mediaType: "movie" | "tv" | "all" = "all",
  timeWindow: "day" | "week" = "week",
  enabled = true
) {
  return useQuery<Movie[]>({
    queryKey: ["catalog", "trending", mediaType, timeWindow],
    queryFn: () => {
      if (mediaType === "movie") return getTrendingMovies(timeWindow);
      if (mediaType === "tv") return getTrendingTV(timeWindow);
      return getTrendingAll(timeWindow);
    },
    enabled,
    staleTime: 1000 * 60 * 10,
    retry: 1,
  });
}

export function usePopular(mediaType: "movie" | "tv" = "movie", enabled = true) {
  return useQuery<Movie[]>({
    queryKey: ["catalog", "popular", mediaType],
    queryFn: () => (mediaType === "tv" ? getPopularTV() : getPopularMovies()),
    enabled,
    staleTime: 1000 * 60 * 10,
    retry: 1,
  });
}

export function useTopRated(mediaType: "movie" | "tv" = "movie", enabled = true) {
  return useQuery<Movie[]>({
    queryKey: ["catalog", "topRated", mediaType],
    queryFn: () => (mediaType === "tv" ? getTopRatedTV() : getTopRatedMovies()),
    enabled,
    staleTime: 1000 * 60 * 10,
    retry: 1,
  });
}

export function useNowPlaying(enabled = true) {
  return useQuery<Movie[]>({
    queryKey: ["catalog", "nowPlaying"],
    queryFn: getNowPlayingMovies,
    enabled,
    staleTime: 1000 * 60 * 10,
    retry: 1,
  });
}

export function useUpcoming(enabled = true) {
  return useQuery<Movie[]>({
    queryKey: ["catalog", "upcoming"],
    queryFn: getUpcomingMovies,
    enabled,
    staleTime: 1000 * 60 * 10,
    retry: 1,
  });
}

export function useSearch(query: string) {
  return useQuery<Movie[]>({
    queryKey: ["catalog", "search", query],
    queryFn: () => searchCatalog(query),
    enabled: query.trim().length > 0,
    staleTime: 1000 * 60 * 5,
    retry: 1,
  });
}

export function useMoviesByGenre(genreId: number | string, mediaType: "movie" | "tv" = "movie", enabled = true) {
  return useQuery<Movie[]>({
    queryKey: ["catalog", "genre", String(genreId), mediaType],
    queryFn: () => (mediaType === "tv" ? discoverTV(String(genreId)) : discoverMovies(String(genreId))),
    enabled,
    staleTime: 1000 * 60 * 10,
    retry: 1,
  });
}

export function useMovieDetails(id: string | null, mediaType: "movie" | "tv" = "movie") {
  return useQuery<MovieDetails>({
    queryKey: ["catalog", "details", id, mediaType],
    queryFn: () => getMediaDetails(id!, mediaType),
    enabled: id !== null,
    staleTime: 1000 * 60 * 30,
    retry: 1,
  });
}

export function useSimilar(id: string | null, mediaType: "movie" | "tv" = "movie") {
  return useQuery<Movie[]>({
    queryKey: ["catalog", "similar", id, mediaType],
    queryFn: () => getSimilarMedia(id!, mediaType),
    enabled: id !== null,
    staleTime: 1000 * 60 * 10,
    retry: 1,
  });
}

export function useUserFavorites(enabled = true) {
  return useQuery<UserMediaItem[]>({
    queryKey: ["userFavorites"],
    queryFn: getFavorites,
    enabled,
    staleTime: 1000 * 60 * 2,
  });
}

export function useUserHistory(enabled = true) {
  return useQuery<UserMediaItem[]>({
    queryKey: ["userHistory"],
    queryFn: getHistory,
    enabled,
    staleTime: 1000 * 60 * 2,
  });
}
