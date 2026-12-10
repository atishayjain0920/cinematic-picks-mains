export interface Movie {
  id: string;
  title: string;
  overview: string;
  posterUrl: string | null;
  backdropUrl: string | null;
  releaseDate: string | null;
  rating: number | null;
  genres: string[];
  mediaType: "movie" | "tv";
  popularity?: number;
  mlScore?: number | null;
}

export interface CastMember {
  id: string;
  name: string;
  character: string;
  profileUrl: string | null;
}

export interface MovieDetails extends Movie {
  runtime: number | null;
  tagline: string | null;
  status: string | null;
  trailerUrl: string | null;
  cast: CastMember[];
  similar: Movie[];
}

export interface Genre {
  id: string;
  name: string;
}

export interface PaginatedMoviesResponse {
  results: Movie[];
}
