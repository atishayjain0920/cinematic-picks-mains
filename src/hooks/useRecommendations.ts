import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  FeedbackAction,
  MLRecommendationResponse,
  getBecauseYouWatched,
  getColdStartRecommendations,
  getForYouRecommendations,
  getMLPopular,
  getMLTrending,
  getSimilarMLRecommendations,
  submitRecommendationFeedback,
} from "@/lib/api";

export function useForYouRecommendations(topN = 15, authKey?: string | null) {
  return useQuery<MLRecommendationResponse>({
    queryKey: ["mlRecommendations", "forYou", topN, authKey || "guest"],
    queryFn: () => getForYouRecommendations(topN),
    staleTime: 1000 * 60 * 5,
    retry: 1,
  });
}

export function useBecauseYouWatched(enabled: boolean, topN = 15) {
  return useQuery<MLRecommendationResponse>({
    queryKey: ["mlRecommendations", "becauseYouWatched", topN],
    queryFn: () => getBecauseYouWatched(topN),
    enabled,
    staleTime: 1000 * 60 * 5,
    retry: 1,
  });
}

export function useSimilarMLRecommendations(movieId: string | null, title?: string, topN = 12) {
  return useQuery<MLRecommendationResponse>({
    queryKey: ["mlRecommendations", "similar", movieId, topN],
    queryFn: () => getSimilarMLRecommendations(movieId!, title, topN),
    enabled: movieId !== null,
    staleTime: 1000 * 60 * 10,
    retry: 1,
  });
}

export function useMLTrending(topN = 15) {
  return useQuery<MLRecommendationResponse>({
    queryKey: ["mlRecommendations", "trending", topN],
    queryFn: () => getMLTrending(topN),
    staleTime: 1000 * 60 * 10,
    retry: 1,
  });
}

export function useMLPopular(topN = 15) {
  return useQuery<MLRecommendationResponse>({
    queryKey: ["mlRecommendations", "popular", topN],
    queryFn: () => getMLPopular(topN),
    staleTime: 1000 * 60 * 10,
    retry: 1,
  });
}

export function useColdStartRecommendations(genres: string[], topN = 15) {
  const genreKey = genres.slice().sort().join(",");
  return useQuery<MLRecommendationResponse>({
    queryKey: ["mlRecommendations", "coldStart", genreKey, topN],
    queryFn: () => getColdStartRecommendations(genres, topN),
    staleTime: 1000 * 60 * 10,
    retry: 1,
  });
}

export function useRecommendationFeedback() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (payload: {
      movieId: number;
      action: FeedbackAction;
      title?: string;
      posterUrl?: string | null;
      mediaType?: "movie" | "tv";
    }) => submitRecommendationFeedback(payload),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["mlRecommendations", "forYou"] });
      queryClient.invalidateQueries({ queryKey: ["mlRecommendations", "becauseYouWatched"] });
      queryClient.invalidateQueries({ queryKey: ["userFavorites"] });
      queryClient.invalidateQueries({ queryKey: ["userHistory"] });
    },
  });
}
