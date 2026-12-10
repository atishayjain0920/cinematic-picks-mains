import { useState, useMemo } from "react";
import { useSearchParams } from "react-router-dom";
import Navbar from "@/components/Navbar";
import HeroSlider from "@/components/HeroSlider";
import MovieRow from "@/components/MovieRow";
import MovieModal from "@/components/MovieModal";
import { Button } from "@/components/ui/button";
import { useTrending, usePopular, useTopRated, useNowPlaying, useMoviesByGenre, useUserFavorites, useUserHistory } from "@/hooks/useCatalog";
import {
  useBecauseYouWatched,
  useColdStartRecommendations,
  useForYouRecommendations,
  useMLPopular,
  useMLTrending,
} from "@/hooks/useRecommendations";
import type { Movie } from "@/types/movie";
import type { UserMediaItem } from "@/lib/api";

const ML_GENRE_OPTIONS = [
  "Action",
  "Science Fiction",
  "Drama",
  "Comedy",
  "Thriller",
  "Horror",
  "Animation",
  "Romance",
  "Adventure",
  "Crime",
];

type FilterType = "all" | "movies" | "tv" | "trending" | "favorites" | "history";

const mapUserItemsToMovies = (items: UserMediaItem[] = []): Movie[] =>
  items.map((item) => ({
    id: item.id,
    title: item.title,
    overview: "Saved from your account list.",
    posterUrl: item.posterUrl || null,
    backdropUrl: item.posterUrl || null,
    releaseDate: null,
    rating: null,
    genres: [],
    mediaType: item.mediaType,
    popularity: 0,
  }));

const Home = () => {
  const [searchParams] = useSearchParams();
  const filter = (searchParams.get("filter") as FilterType) || "all";
  const [selectedMovie, setSelectedMovie] = useState<Movie | null>(null);

  const isMovieTab = filter === "all" || filter === "movies";
  const isTvTab = filter === "all" || filter === "tv";
  const isTrendingTab = filter === "all" || filter === "trending";

  // Fetch TMDB data only for active filter to prevent redundant API calls
  const { data: trending, isLoading: trendingLoading, isError: trendingError, refetch: refetchTrending } = useTrending("all", "week", isTrendingTab);
  const { data: trendingMovies, isLoading: trendingMoviesLoading, isError: trendingMoviesError, refetch: refetchTrendingMovies } = useTrending("movie", "week", filter === "movies" || filter === "trending");
  const { data: trendingTV, isLoading: trendingTVLoading, isError: trendingTVError, refetch: refetchTrendingTV } = useTrending("tv", "week", filter === "tv" || filter === "trending");
  const { data: popularMovies, isLoading: popularMoviesLoading, isError: popularMoviesError, refetch: refetchPopularMovies } = usePopular("movie", isMovieTab || filter === "trending");
  const { data: topRatedMovies, isLoading: topRatedMoviesLoading, isError: topRatedMoviesError, refetch: refetchTopRatedMovies } = useTopRated("movie", isMovieTab);
  const { data: nowPlaying, isLoading: nowPlayingLoading, isError: nowPlayingError, refetch: refetchNowPlaying } = useNowPlaying(isMovieTab);
  const { data: popularTV, isLoading: popularTVLoading, isError: popularTVError, refetch: refetchPopularTV } = usePopular("tv", isTvTab || filter === "trending");
  const { data: topRatedTV, isLoading: topRatedTVLoading, isError: topRatedTVError, refetch: refetchTopRatedTV } = useTopRated("tv", filter === "tv");
  const token = localStorage.getItem("movieflix_token");
  const [selectedGenres, setSelectedGenres] = useState<string[]>(["Action", "Science Fiction"]);
  const shouldLoadFavorites = filter === "favorites" && !!token;
  const shouldLoadHistory = filter === "history" && !!token;
  const { data: userFavorites, isLoading: favoritesLoading } = useUserFavorites(shouldLoadFavorites);
  const { data: userHistory, isLoading: historyLoading } = useUserHistory(shouldLoadHistory);

  // ML Recommendation queries
  const {
    data: forYouData,
    isLoading: forYouLoading,
    isError: forYouError,
    refetch: refetchForYou,
  } = useForYouRecommendations(15, token);
  const {
    data: becauseWatchedData,
    isLoading: becauseWatchedLoading,
    isError: becauseWatchedError,
    refetch: refetchBecauseWatched,
  } = useBecauseYouWatched(!!token, 15);
  const {
    data: mlTrendingData,
    isLoading: mlTrendingLoading,
    isError: mlTrendingError,
    refetch: refetchMlTrending,
  } = useMLTrending(15);
  const {
    data: mlPopularData,
    isLoading: mlPopularLoading,
    isError: mlPopularError,
    refetch: refetchMlPopular,
  } = useMLPopular(15);
  const {
    data: genreRecData,
    isLoading: genreRecLoading,
    isError: genreRecError,
    refetch: refetchGenreRec,
  } = useColdStartRecommendations(selectedGenres, 15);

  const toggleGenre = (genre: string) => {
    setSelectedGenres((prev) =>
      prev.includes(genre) ? (prev.length > 1 ? prev.filter((g) => g !== genre) : prev) : [...prev, genre]
    );
  };
  
  // Genre data for movies (only fetched when movie rows are visible)
  const { data: action, isLoading: actionLoading, isError: actionError, refetch: refetchAction } = useMoviesByGenre(28, "movie", isMovieTab);
  const { data: comedy, isLoading: comedyLoading, isError: comedyError, refetch: refetchComedy } = useMoviesByGenre(35, "movie", isMovieTab);
  const { data: thriller, isLoading: thrillerLoading, isError: thrillerError, refetch: refetchThriller } = useMoviesByGenre(53, "movie", isMovieTab);
  const { data: scifi, isLoading: scifiLoading, isError: scifiError, refetch: refetchScifi } = useMoviesByGenre(878, "movie", isMovieTab);
  const { data: horror, isLoading: horrorLoading, isError: horrorError, refetch: refetchHorror } = useMoviesByGenre(27, "movie", isMovieTab);
  const { data: romance, isLoading: romanceLoading, isError: romanceError, refetch: refetchRomance } = useMoviesByGenre(10749, "movie", filter === "movies");

  // TV Genre data (only fetched on TV tab)
  const { data: actionTV, isLoading: actionTVLoading, isError: actionTVError, refetch: refetchActionTV } = useMoviesByGenre(10759, "tv", filter === "tv");
  const { data: dramaTV, isLoading: dramaTVLoading, isError: dramaTVError, refetch: refetchDramaTV } = useMoviesByGenre(18, "tv", filter === "tv");
  const { data: comedyTV, isLoading: comedyTVLoading, isError: comedyTVError, refetch: refetchComedyTV } = useMoviesByGenre(35, "tv", filter === "tv");
  const { data: crimeTV, isLoading: crimeTVLoading, isError: crimeTVError, refetch: refetchCrimeTV } = useMoviesByGenre(80, "tv", filter === "tv");

  // Get hero slider content, loading, and error states based on filter
  const heroState = useMemo(() => {
    switch (filter) {
      case "movies":
        return {
          movies: trendingMovies || [],
          isLoading: trendingMoviesLoading,
          isError: trendingMoviesError,
          onRetry: () => refetchTrendingMovies(),
        };
      case "tv":
        return {
          movies: trendingTV || [],
          isLoading: trendingTVLoading,
          isError: trendingTVError,
          onRetry: () => refetchTrendingTV(),
        };
      case "trending":
        return {
          movies: trending?.length ? trending : mlTrendingData?.recommendations || [],
          isLoading: trendingLoading && mlTrendingLoading,
          isError: trendingError && mlTrendingError,
          onRetry: () => {
            refetchTrending();
            refetchMlTrending();
          },
        };
      case "favorites":
        return {
          movies: mapUserItemsToMovies(userFavorites),
          isLoading: favoritesLoading,
          isError: false,
        };
      case "history":
        return {
          movies: mapUserItemsToMovies(userHistory),
          isLoading: historyLoading,
          isError: false,
        };
      default: {
        const fallbackHero = trending?.length
          ? trending
          : mlTrendingData?.recommendations?.length
            ? mlTrendingData.recommendations
            : mlPopularData?.recommendations || [];
        return {
          movies: fallbackHero,
          isLoading: trendingLoading && mlTrendingLoading && mlPopularLoading,
          isError: trendingError && mlTrendingError && mlPopularError,
          onRetry: () => {
            refetchTrending();
            refetchMlTrending();
            refetchMlPopular();
          },
        };
      }
    }
  }, [
    filter,
    trending,
    trendingLoading,
    trendingError,
    refetchTrending,
    trendingMovies,
    trendingMoviesLoading,
    trendingMoviesError,
    refetchTrendingMovies,
    trendingTV,
    trendingTVLoading,
    trendingTVError,
    refetchTrendingTV,
    mlTrendingData,
    mlTrendingLoading,
    mlTrendingError,
    refetchMlTrending,
    mlPopularData,
    mlPopularLoading,
    mlPopularError,
    refetchMlPopular,
    userFavorites,
    favoritesLoading,
    userHistory,
    historyLoading,
  ]);

  // Render content based on filter
  const renderContent = () => {
    switch (filter) {
      case "movies":
        return (
          <>
            <MovieRow title="Trending Movies" movies={trendingMovies || []} isLoading={trendingMoviesLoading} isError={trendingMoviesError} onRetry={() => refetchTrendingMovies()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Popular Movies" movies={popularMovies || []} isLoading={popularMoviesLoading} isError={popularMoviesError} onRetry={() => refetchPopularMovies()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Now Playing" movies={nowPlaying || []} isLoading={nowPlayingLoading} isError={nowPlayingError} onRetry={() => refetchNowPlaying()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Top Rated Movies" movies={topRatedMovies || []} isLoading={topRatedMoviesLoading} isError={topRatedMoviesError} onRetry={() => refetchTopRatedMovies()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Action" movies={action || []} isLoading={actionLoading} isError={actionError} onRetry={() => refetchAction()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Comedy" movies={comedy || []} isLoading={comedyLoading} isError={comedyError} onRetry={() => refetchComedy()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Thriller" movies={thriller || []} isLoading={thrillerLoading} isError={thrillerError} onRetry={() => refetchThriller()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Sci-Fi" movies={scifi || []} isLoading={scifiLoading} isError={scifiError} onRetry={() => refetchScifi()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Horror" movies={horror || []} isLoading={horrorLoading} isError={horrorError} onRetry={() => refetchHorror()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Romance" movies={romance || []} isLoading={romanceLoading} isError={romanceError} onRetry={() => refetchRomance()} onMovieClick={setSelectedMovie} />
          </>
        );
      
      case "tv":
        return (
          <>
            <MovieRow title="Trending TV Shows" movies={trendingTV || []} isLoading={trendingTVLoading} isError={trendingTVError} onRetry={() => refetchTrendingTV()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Popular TV Shows" movies={popularTV || []} isLoading={popularTVLoading} isError={popularTVError} onRetry={() => refetchPopularTV()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Top Rated TV Shows" movies={topRatedTV || []} isLoading={topRatedTVLoading} isError={topRatedTVError} onRetry={() => refetchTopRatedTV()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Action & Adventure" movies={actionTV || []} isLoading={actionTVLoading} isError={actionTVError} onRetry={() => refetchActionTV()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Drama" movies={dramaTV || []} isLoading={dramaTVLoading} isError={dramaTVError} onRetry={() => refetchDramaTV()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Comedy" movies={comedyTV || []} isLoading={comedyTVLoading} isError={comedyTVError} onRetry={() => refetchComedyTV()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Crime" movies={crimeTV || []} isLoading={crimeTVLoading} isError={crimeTVError} onRetry={() => refetchCrimeTV()} onMovieClick={setSelectedMovie} />
          </>
        );
      
      case "trending":
        return (
          <>
            <MovieRow title="Trending This Week" movies={trending || []} isLoading={trendingLoading} isError={trendingError} onRetry={() => refetchTrending()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Trending Movies" movies={trendingMovies || []} isLoading={trendingMoviesLoading} isError={trendingMoviesError} onRetry={() => refetchTrendingMovies()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Trending TV Shows" movies={trendingTV || []} isLoading={trendingTVLoading} isError={trendingTVError} onRetry={() => refetchTrendingTV()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Popular Right Now" movies={popularMovies || []} isLoading={popularMoviesLoading} isError={popularMoviesError} onRetry={() => refetchPopularMovies()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Hot TV Series" movies={popularTV || []} isLoading={popularTVLoading} isError={popularTVError} onRetry={() => refetchPopularTV()} onMovieClick={setSelectedMovie} />
          </>
        );

      case "favorites":
        return (
          <MovieRow
            title="My Favorites"
            movies={mapUserItemsToMovies(userFavorites)}
            isLoading={favoritesLoading}
            onMovieClick={setSelectedMovie}
          />
        );

      case "history":
        return (
          <MovieRow
            title="Watch History"
            movies={mapUserItemsToMovies(userHistory)}
            isLoading={historyLoading}
            onMovieClick={setSelectedMovie}
          />
        );
      
      default: // "all"
        return (
          <>
            <MovieRow
              title="Recommended For You"
              subtitle={token ? "Personalized using your watch history and feedback" : "Popular & curated picks for you"}
              movies={forYouData?.recommendations || []}
              isLoading={forYouLoading}
              isError={forYouError}
              onRetry={() => refetchForYou()}
              emptyMessage="Watch or like a few movies to unlock personalized recommendations."
              onMovieClick={setSelectedMovie}
            />
            {token && (becauseWatchedLoading || (becauseWatchedData?.recommendations?.length ?? 0) > 0 || becauseWatchedError) && (
              <MovieRow
                title={
                  becauseWatchedData?.seedMovie?.title
                    ? `Because You Watched ${becauseWatchedData.seedMovie.title}`
                    : "Because You Watched"
                }
                movies={becauseWatchedData?.recommendations || []}
                isLoading={becauseWatchedLoading}
                isError={becauseWatchedError}
                onRetry={() => refetchBecauseWatched()}
                onMovieClick={setSelectedMovie}
              />
            )}
            <div className="mb-4 px-4 md:px-8">
              <p className="text-xs font-medium text-muted-foreground uppercase tracking-wider mb-2">
                Personalized Genre Picks
              </p>
              <div className="flex flex-wrap gap-2">
                {ML_GENRE_OPTIONS.map((genre) => {
                  const active = selectedGenres.includes(genre);
                  return (
                    <Button
                      key={genre}
                      size="sm"
                      variant={active ? "default" : "outline"}
                      onClick={() => toggleGenre(genre)}
                      className="rounded-full text-xs"
                    >
                      {genre}
                    </Button>
                  );
                })}
              </div>
            </div>
            <MovieRow
              title="Discover Movies"
              subtitle={`Top picks for ${selectedGenres.join(", ")}`}
              movies={genreRecData?.recommendations || []}
              isLoading={genreRecLoading}
              isError={genreRecError}
              onRetry={() => refetchGenreRec()}
              emptyMessage="No genre recommendations found. Try selecting another genre."
              onMovieClick={setSelectedMovie}
            />
            <MovieRow
              title="Trending Movies"
              movies={mlTrendingData?.recommendations?.length ? mlTrendingData.recommendations : trending || []}
              isLoading={mlTrendingLoading && trendingLoading}
              isError={mlTrendingError && trendingError && !trending?.length}
              onRetry={() => {
                refetchMlTrending();
                refetchTrending();
              }}
              onMovieClick={setSelectedMovie}
            />
            <MovieRow
              title="Popular Movies"
              movies={mlPopularData?.recommendations?.length ? mlPopularData.recommendations : popularMovies || []}
              isLoading={mlPopularLoading && popularMoviesLoading}
              isError={mlPopularError && popularMoviesError && !popularMovies?.length}
              onRetry={() => {
                refetchMlPopular();
                refetchPopularMovies();
              }}
              onMovieClick={setSelectedMovie}
            />
            <MovieRow title="Now Playing" movies={nowPlaying || []} isLoading={nowPlayingLoading} isError={nowPlayingError} onRetry={() => refetchNowPlaying()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Top Rated" movies={topRatedMovies || []} isLoading={topRatedMoviesLoading} isError={topRatedMoviesError} onRetry={() => refetchTopRatedMovies()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Popular TV Shows" movies={popularTV || []} isLoading={popularTVLoading} isError={popularTVError} onRetry={() => refetchPopularTV()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Action" movies={action || []} isLoading={actionLoading} isError={actionError} onRetry={() => refetchAction()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Comedy" movies={comedy || []} isLoading={comedyLoading} isError={comedyError} onRetry={() => refetchComedy()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Thriller" movies={thriller || []} isLoading={thrillerLoading} isError={thrillerError} onRetry={() => refetchThriller()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Sci-Fi" movies={scifi || []} isLoading={scifiLoading} isError={scifiError} onRetry={() => refetchScifi()} onMovieClick={setSelectedMovie} />
            <MovieRow title="Horror" movies={horror || []} isLoading={horrorLoading} isError={horrorError} onRetry={() => refetchHorror()} onMovieClick={setSelectedMovie} />
          </>
        );
    }
  };

  return (
    <div className="min-h-screen bg-background">
      <Navbar onMovieSelect={setSelectedMovie} />

      {/* Hero Slider */}
      <HeroSlider
        movies={heroState.movies}
        isLoading={heroState.isLoading}
        isError={heroState.isError}
        onRetry={heroState.onRetry}
        onMovieClick={setSelectedMovie}
      />

      {/* Content rows with fade animation */}
      <div className="relative z-10 -mt-20 pb-16 animate-fade-in" key={filter}>
        {renderContent()}
      </div>

      {/* Movie modal */}
      <MovieModal movie={selectedMovie} onClose={() => setSelectedMovie(null)} onMovieSelect={setSelectedMovie} />
    </div>
  );
};

export default Home;
