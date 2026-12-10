import { X, Play, Star, Clock, Calendar, Heart, ThumbsUp, ThumbsDown, EyeOff, CheckCircle2, Bookmark } from "lucide-react";
import type { Movie } from "@/types/movie";
import { useMovieDetails, useSimilar } from "@/hooks/useCatalog";
import { useRecommendationFeedback, useSimilarMLRecommendations } from "@/hooks/useRecommendations";
import { Button } from "@/components/ui/button";
import MovieCard from "./MovieCard";
import { useEffect, useState } from "react";
import { FeedbackAction, addFavorite, addHistory, getFavorites, removeFavorite } from "@/lib/api";
import { toast } from "sonner";

interface MovieModalProps {
  movie: Movie | null;
  onClose: () => void;
  onMovieSelect?: (movie: Movie) => void;
}

const MovieModal = ({ movie, onClose, onMovieSelect }: MovieModalProps) => {
  const mediaType = movie?.mediaType || "movie";
  const movieTitle = movie?.title;
  const { data: details } = useMovieDetails(movie?.id || null, mediaType);
  const {
    data: mlSimilar,
    isLoading: mlSimilarLoading,
    isError: mlSimilarError,
    refetch: refetchMlSimilar,
  } = useSimilarMLRecommendations(movie?.id || null, movieTitle, 10);
  const { data: catalogSimilar } = useSimilar(movie?.id || null, mediaType);
  const feedbackMutation = useRecommendationFeedback();
  const [isFavorite, setIsFavorite] = useState(false);
  const [submittedAction, setSubmittedAction] = useState<FeedbackAction | null>(null);

  // Prevent body scroll when modal is open
  useEffect(() => {
    if (movie) {
      document.body.style.overflow = "hidden";
    }
    return () => {
      document.body.style.overflow = "";
    };
  }, [movie]);

  useEffect(() => {
    if (!movie) return;
    setSubmittedAction(null);

    const token = localStorage.getItem("movieflix_token");
    if (!token) return;

    const title = movie.title || "Untitled";

    addHistory({
      movieId: movie.id,
      mediaType,
      title,
      posterUrl: movie.posterUrl,
    }).catch(() => {
      // non-blocking
    });

    getFavorites()
      .then((items) => {
        setIsFavorite(items.some((item) => item.id === movie.id && item.mediaType === mediaType));
      })
      .catch(() => {
        // ignore
      });
  }, [movie, mediaType]);

  if (!movie) return null;

  const title = details?.title || movie.title || "Untitled";
  const year = (details?.releaseDate || movie.releaseDate)?.split("-")[0];
  const runtime = details?.runtime;
  const ratingVal = details?.rating ?? movie.rating;
  const rating = ratingVal !== null && ratingVal !== undefined ? ratingVal.toFixed(1) : "N/A";
  const genres = details?.genres?.length ? details.genres : movie.genres;
  const trailerUrl = details?.trailerUrl || null;

  const onToggleFavorite = async () => {
    const token = localStorage.getItem("movieflix_token");
    if (!token) {
      toast.error("Please sign in to manage favorites");
      return;
    }

    try {
      if (isFavorite) {
        await removeFavorite(movie.id, mediaType);
        setIsFavorite(false);
        toast.success("Removed from favorites");
      } else {
        await addFavorite({
          movieId: movie.id,
          mediaType,
          title,
          posterUrl: movie.posterUrl,
        });
        setIsFavorite(true);
        toast.success("Added to favorites");
      }
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "Failed to update favorites");
    }
  };

  const onSendFeedback = async (action: FeedbackAction) => {
    const token = localStorage.getItem("movieflix_token");
    if (!token) {
      toast.error("Please sign in to submit recommendation feedback");
      return;
    }

    try {
      const res = await feedbackMutation.mutateAsync({
        movieId: Number(movie.id),
        action,
        title,
        posterUrl: movie.posterUrl,
        mediaType,
      });
      setSubmittedAction(action);
      if (action === "watchlist") {
        setIsFavorite(true);
      }
      if (res.deduplicated) {
        toast.info("Feedback already recorded for this movie");
      } else {
        toast.success(`Saved feedback: ${action.replace("_", " ")}`);
      }
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "Failed to submit feedback");
    }
  };

  const similarMovies =
    mlSimilar?.recommendations && mlSimilar.recommendations.length > 0
      ? mlSimilar.recommendations
      : details?.similar?.length
        ? details.similar
        : catalogSimilar || [];

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center p-4 md:p-8 overflow-y-auto"
      onClick={onClose}
    >
      {/* Backdrop */}
      <div className="fixed inset-0 bg-black/80 backdrop-blur-sm animate-fade-in" />

      {/* Modal content */}
      <div
        className="relative w-full max-w-4xl my-8 bg-card rounded-2xl overflow-hidden shadow-2xl animate-scale-in"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Close button */}
        <button
          onClick={onClose}
          className="absolute top-4 right-4 z-20 p-2 bg-black/50 hover:bg-black/70 rounded-full transition-colors"
        >
          <X className="w-5 h-5 text-foreground" />
        </button>

        {/* Hero image */}
        <div className="relative h-64 md:h-96">
          <img
            src={movie.backdropUrl || movie.posterUrl || "/placeholder.svg"}
            alt={title}
            className="w-full h-full object-cover"
          />
          <div className="absolute inset-0 bg-gradient-to-t from-card via-card/50 to-transparent" />
          <div className="absolute inset-0 bg-gradient-to-r from-card/80 to-transparent" />

          {/* Poster (desktop) */}
          <div className="hidden md:block absolute -bottom-16 left-8 w-40 h-60 rounded-xl overflow-hidden shadow-2xl border-4 border-card">
            <img
              src={movie.posterUrl || "/placeholder.svg"}
              alt={title}
              className="w-full h-full object-cover"
            />
          </div>
        </div>

        {/* Content */}
        <div className="p-6 md:pl-56 md:pr-8 md:pt-6">
          {/* Title */}
          <h2 className="text-2xl md:text-4xl font-bold font-display text-foreground mb-3">
            {title}
          </h2>

          {/* Meta info */}
          <div className="flex flex-wrap items-center gap-4 mb-4 text-muted-foreground">
            <div className="flex items-center gap-1">
              <Star className="w-5 h-5 text-yellow-400 fill-yellow-400" />
              <span className="font-semibold text-foreground">{rating}</span>
            </div>
            {year && (
              <div className="flex items-center gap-1">
                <Calendar className="w-4 h-4" />
                <span>{year}</span>
              </div>
            )}
            {runtime && (
              <div className="flex items-center gap-1">
                <Clock className="w-4 h-4" />
                <span>{runtime} min</span>
              </div>
            )}
            <span className="bg-primary/20 text-primary px-2 py-0.5 rounded text-sm uppercase font-medium">
              {mediaType === "tv" ? "TV Series" : "Movie"}
            </span>
          </div>

          {/* Genres */}
          {genres.length > 0 && (
            <div className="flex flex-wrap gap-2 mb-4">
              {genres.map((genre) => (
                <span
                  key={genre}
                  className="bg-white/10 text-foreground px-3 py-1 rounded-full text-sm"
                >
                  {genre}
                </span>
              ))}
            </div>
          )}

          {/* Tagline */}
          {details?.tagline && (
            <p className="text-lg italic text-muted-foreground mb-4">
              "{details.tagline}"
            </p>
          )}

          {/* Overview */}
          <div className="mb-6">
            <h3 className="text-lg font-semibold text-foreground mb-2">Overview</h3>
            <p className="text-muted-foreground leading-relaxed">
              {details?.overview || movie.overview || "No overview available."}
            </p>
          </div>

          {/* Action buttons */}
          <div className="flex flex-wrap gap-3 mb-8">
            {trailerUrl && (
              <Button
                size="lg"
                className="gap-2 bg-primary hover:bg-primary/90 glow-effect"
                asChild
              >
                <a
                  href={trailerUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  <Play className="w-5 h-5 fill-current" />
                  Watch Trailer
                </a>
              </Button>
            )}

            <Button
              size="lg"
              variant={isFavorite ? "default" : "outline"}
              className="gap-2"
              onClick={onToggleFavorite}
            >
              <Heart className={`w-5 h-5 ${isFavorite ? "fill-current" : ""}`} />
              {isFavorite ? "Favorited" : "Add Favorite"}
            </Button>
          </div>

          {/* Recommendation Feedback Controls */}
          <div className="mb-8 rounded-xl border border-white/10 bg-white/5 p-4">
            <p className="text-xs font-medium text-muted-foreground uppercase tracking-wider mb-3">
              Personalize Your Feed
            </p>
            <div className="flex flex-wrap gap-2">
              <Button
                size="sm"
                variant={submittedAction === "like" ? "default" : "outline"}
                disabled={feedbackMutation.isPending}
                onClick={() => onSendFeedback("like")}
                className="gap-1.5"
              >
                <ThumbsUp className="w-4 h-4" />
                Like
              </Button>
              <Button
                size="sm"
                variant={submittedAction === "dislike" ? "destructive" : "outline"}
                disabled={feedbackMutation.isPending}
                onClick={() => onSendFeedback("dislike")}
                className="gap-1.5"
              >
                <ThumbsDown className="w-4 h-4" />
                Dislike
              </Button>
              <Button
                size="sm"
                variant={submittedAction === "not_interested" ? "secondary" : "outline"}
                disabled={feedbackMutation.isPending}
                onClick={() => onSendFeedback("not_interested")}
                className="gap-1.5"
              >
                <EyeOff className="w-4 h-4" />
                Not Interested
              </Button>
              <Button
                size="sm"
                variant={submittedAction === "watched" ? "default" : "outline"}
                disabled={feedbackMutation.isPending}
                onClick={() => onSendFeedback("watched")}
                className="gap-1.5"
              >
                <CheckCircle2 className="w-4 h-4" />
                Already Watched
              </Button>
              <Button
                size="sm"
                variant={submittedAction === "watchlist" ? "default" : "outline"}
                disabled={feedbackMutation.isPending}
                onClick={() => onSendFeedback("watchlist")}
                className="gap-1.5"
              >
                <Bookmark className="w-4 h-4" />
                Save to Watchlist
              </Button>
            </div>
          </div>

          {/* Cast */}
          {details?.cast && details.cast.length > 0 && (
            <div className="mb-8">
              <h3 className="text-lg font-semibold text-foreground mb-3">Cast</h3>
              <div className="flex gap-3 overflow-x-auto scrollbar-hide pb-2">
                {details.cast.slice(0, 10).map((actor) => (
                  <div key={actor.id} className="flex-shrink-0 text-center w-20">
                    <div className="w-16 h-16 mx-auto rounded-full overflow-hidden bg-muted mb-2">
                      <img
                        src={actor.profileUrl || "/placeholder.svg"}
                        alt={actor.name}
                        className="w-full h-full object-cover"
                        loading="lazy"
                      />
                    </div>
                    <p className="text-xs font-medium text-foreground truncate">{actor.name}</p>
                    <p className="text-xs text-muted-foreground truncate">{actor.character}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Similar / Recommendations */}
          <div>
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-lg font-semibold text-foreground">Similar Movies</h3>
              {mlSimilarError && (
                <Button size="sm" variant="ghost" onClick={() => refetchMlSimilar()}>
                  Retry ML
                </Button>
              )}
            </div>
            {mlSimilarLoading ? (
              <div className="flex gap-3 overflow-hidden pb-2">
                {Array.from({ length: 6 }).map((_, i) => (
                  <div key={i} className="w-32 h-48 flex-shrink-0 skeleton rounded-lg" />
                ))}
              </div>
            ) : similarMovies.length > 0 ? (
              <div className="flex gap-3 overflow-x-auto scrollbar-hide pb-2">
                {similarMovies.slice(0, 8).map((rec) => (
                  <MovieCard
                    key={rec.id}
                    movie={{ ...rec, mediaType: rec.mediaType || mediaType }}
                    size="sm"
                    onClick={(m) => {
                      onMovieSelect?.(m);
                    }}
                  />
                ))}
              </div>
            ) : (
              <p className="text-sm text-muted-foreground">No similar movies found.</p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

export default MovieModal;
