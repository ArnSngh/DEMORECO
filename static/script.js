const buildEnv = import.meta.env || {};

function normalizePublicOrigin(value, allowSameOrigin = true) {
    if (typeof value !== "string" || !value.trim()) {
        return "";
    }
    try {
        const parsed = new URL(value.trim(), window.location.origin);
        const localHttp =
            parsed.protocol === "http:" &&
            ["localhost", "127.0.0.1"].includes(parsed.hostname);
        if (
            (parsed.protocol !== "https:" && !localHttp) ||
            parsed.username ||
            parsed.password ||
            !["", "/"].includes(parsed.pathname) ||
            parsed.search ||
            parsed.hash ||
            (!allowSameOrigin && parsed.origin === window.location.origin)
        ) {
            return "";
        }
        return parsed.origin;
    } catch {
        return "";
    }
}

const apiBaseUrl = normalizePublicOrigin(buildEnv.VITE_API_BASE_URL);
import {
    getMovieFeedbackAction,
    getMovieFeedbackValue,
    MOVIE_FEEDBACK_ACTIONS,
} from "./movie_feedback.js";

const sessionStorageKey = "demoreco.auth.session";
const elements = {
    accountLabel: document.getElementById("account-label"),
    authDialog: document.getElementById("auth-dialog"),
    authEmail: document.getElementById("auth-email"),
    authForm: document.getElementById("auth-form"),
    authLogout: document.getElementById("auth-logout"),
    authOpen: document.getElementById("auth-open"),
    authStatus: document.getElementById("auth-status"),
    chatForm: document.getElementById("chat-form"),
    chatInput: document.getElementById("chat-input"),
    chatMessages: document.getElementById("chat-messages"),
    chatStatus: document.getElementById("chat-status"),
    clearFilters: document.getElementById("clear-filters"),
    deletePreferences: document.getElementById("delete-preferences"),
    genreFilter: document.getElementById("genre-filter"),
    genrePreferenceControls: document.getElementById("genre-preference-controls"),
    methodFilter: document.getElementById("method-filter"),
    movieDetailContent: document.getElementById("movie-detail-content"),
    movieDialog: document.getElementById("movie-dialog"),
    movieDislike: document.getElementById("movie-dislike"),
    movieLike: document.getElementById("movie-like"),
    movieWatchlist: document.getElementById("movie-watchlist"),
    moviesGrid: document.getElementById("movies-grid"),
    pageStatus: document.getElementById("page-status"),
    personalizedButton: document.getElementById("personalized-button"),
    preferencesPanel: document.getElementById("preferences-panel"),
    preferencesStatus: document.getElementById("preferences-status"),
    savedPreferences: document.getElementById("saved-preferences"),
    searchForm: document.getElementById("search-form"),
    searchInput: document.getElementById("search-input"),
    similarGrid: document.getElementById("similar-grid"),
    watchlistGrid: document.getElementById("watchlist-grid"),
    watchlistSection: document.getElementById("watchlist-section"),
    watchlistToggle: document.getElementById("watchlist-toggle"),
    yearFilter: document.getElementById("year-filter"),
};

let publicConfig = {
    supabaseUrl: "",
    supabaseAnonKey: "",
};
let authSession = readSession();
let activeMovie = null;
let lastSearchQuery = "";
let genres = [];
let conversationHistory = [];
let watchlistIds = new Set();
let movieFeedbackById = new Map();

function readSession() {
    try {
        const stored = sessionStorage.getItem(sessionStorageKey);
        const parsed = stored ? JSON.parse(stored) : null;
        return parsed && typeof parsed.access_token === "string" ? parsed : null;
    } catch {
        return null;
    }
}

function saveSession(session) {
    authSession =
        session && typeof session.access_token === "string"
            ? {
                  access_token: session.access_token,
                  refresh_token:
                      typeof session.refresh_token === "string"
                          ? session.refresh_token
                          : "",
                  expires_at: session.expires_at || null,
                  expires_in: session.expires_in || null,
                  user: {
                      email:
                          session.user &&
                          typeof session.user.email === "string"
                              ? session.user.email
                              : "",
                  },
              }
            : null;
    if (authSession) {
        try {
            sessionStorage.setItem(sessionStorageKey, JSON.stringify(authSession));
        } catch {
            // Keep the session in memory if browser storage is unavailable.
        }
    } else {
        try {
            sessionStorage.removeItem(sessionStorageKey);
        } catch {
            authSession = null;
        }
    }
    updateAccountUi();
}

function setStatus(element, message, isError = false) {
    element.textContent = message;
    element.classList.toggle("is-error", isError);
}

function apiUrl(path) {
    if (buildEnv.PROD === true && !apiBaseUrl) {
        throw new Error(
            "The backend URL is missing or invalid. Set VITE_API_BASE_URL in Vercel.",
        );
    }
    return `${apiBaseUrl}${path}`;
}

async function readJsonResponse(response) {
    let payload = {};
    try {
        payload = await response.json();
    } catch {
        if (response.status === 204) {
            return {};
        }
        throw new Error(
            response.ok
                ? "The backend returned an invalid response. Check VITE_API_BASE_URL."
                : `The request failed (${response.status}).`,
        );
    }
    if (!response.ok) {
        throw new Error(
            payload.error && typeof payload.error.message === "string"
                ? payload.error.message
                : `The request failed (${response.status}).`,
        );
    }
    return payload;
}

async function refreshAuthSession() {
    if (!authSession || !authSession.refresh_token || !publicConfig.supabaseUrl) {
        return false;
    }
    try {
        const response = await fetch(
            `${publicConfig.supabaseUrl.replace(/\/+$/, "")}/auth/v1/token?grant_type=refresh_token`,
            {
                method: "POST",
                headers: {
                    apikey: publicConfig.supabaseAnonKey,
                    "Content-Type": "application/json",
                },
                body: JSON.stringify({ refresh_token: authSession.refresh_token }),
            },
        );
        if (!response.ok) {
            saveSession(null);
            return false;
        }
        saveSession(await response.json());
        return Boolean(authSession);
    } catch {
        return false;
    }
}

async function apiRequest(path, options = {}, canRefresh = true) {
    const headers = new Headers(options.headers || {});
    if (options.body && !headers.has("Content-Type")) {
        headers.set("Content-Type", "application/json");
    }
    if (authSession && authSession.access_token) {
        headers.set("Authorization", `Bearer ${authSession.access_token}`);
    }

    let response;
    try {
        response = await fetch(apiUrl(path), { ...options, headers });
    } catch {
        throw new Error("Could not reach DEMORECO. Please try again.");
    }
    if (
        response.status === 401 &&
        canRefresh &&
        await refreshAuthSession()
    ) {
        return apiRequest(path, options, false);
    }
    return readJsonResponse(response);
}

async function loadPublicConfig() {
    try {
        const response = await fetch(apiUrl("/api/config"));
        if (!response.ok) {
            return;
        }
        const config = await response.json();
        const publicKey =
            config.supabase_publishable_key || config.supabase_anon_key;
        publicConfig = {
            supabaseUrl: normalizePublicOrigin(config.supabase_url),
            supabaseAnonKey:
                typeof publicKey === "string" ? publicKey : "",
        };
    } catch {
        // Public configuration is optional for browsing the movie catalog.
    }
}

function updateAccountUi() {
    const signedIn = Boolean(authSession && authSession.access_token);
    const email = authSession && authSession.user && authSession.user.email;
    const hasFilters = Boolean(
        elements.genreFilter.value || elements.yearFilter.value.trim(),
    );
    elements.accountLabel.textContent = signedIn && email ? email : "Guest";
    elements.authOpen.hidden = signedIn;
    elements.authLogout.hidden = !signedIn;
    elements.watchlistToggle.hidden = !signedIn;
    elements.preferencesPanel.hidden = !signedIn;
    elements.personalizedButton.hidden =
        !signedIn || !lastSearchQuery || hasFilters;
}

function posterUrl(path, size = "w500") {
    if (
        typeof path !== "string" ||
        path.startsWith("//") ||
        !/^\/[A-Za-z0-9._/-]+$/.test(path) ||
        path.includes("..")
    ) {
        return "";
    }
    return `https://image.tmdb.org/t/p/${size}${path}`;
}

function makeElement(tag, className, text) {
    const element = document.createElement(tag);
    if (className) {
        element.className = className;
    }
    if (text !== undefined) {
        element.textContent = text;
    }
    return element;
}

function movieTitle(movie) {
    return movie.tmdb_title || movie.title || "Untitled movie";
}

function movieYear(movie) {
    const releaseDate = movie.release_date;
    if (typeof releaseDate !== "string") {
        return "";
    }
    const year = releaseDate.slice(0, 4);
    return /^\d{4}$/.test(year) ? year : "";
}

function createMovieCard(movie, options = {}) {
    const card = makeElement("article", "movie-card");
    const openButton = makeElement("button", "movie-card-open");
    openButton.type = "button";
    openButton.setAttribute("aria-label", `View details for ${movieTitle(movie)}`);

    const posterPath = posterUrl(movie.poster_path);
    if (posterPath) {
        const image = makeElement("img", "movie-poster");
        image.src = posterPath;
        image.alt = `${movieTitle(movie)} poster`;
        image.loading = "lazy";
        image.decoding = "async";
        image.addEventListener("error", () => image.remove(), { once: true });
        openButton.append(image);
    } else {
        openButton.append(makeElement("span", "poster-placeholder", "DEMO RECO"));
    }

    const info = makeElement("span", "movie-card-info");
    info.append(makeElement("span", "movie-title", movieTitle(movie)));
    const metadata = [
        movieYear(movie),
        Number.isFinite(Number(movie.vote_average)) && Number(movie.vote_average) > 0
            ? `★ ${Number(movie.vote_average).toFixed(1)}`
            : "",
    ].filter(Boolean);
    if (metadata.length) {
        info.append(makeElement("span", "movie-meta", metadata.join("  ·  ")));
    }
    const genresText = movie.tmdb_genres || movie.genres || "";
    if (genresText) {
        info.append(makeElement("span", "movie-genres", genresText));
    }
    let explanation = movie.explanation || movie.recommendation_reason;
    if (
        (typeof explanation !== "string" || !explanation.trim()) &&
        options.recommendation
    ) {
        const overview = movie.tmdb_overview || movie.overview;
        const genres = movie.tmdb_genres || movie.genres;
        if (typeof overview === "string" && overview.trim()) {
            const summary = overview.trim().split(". ", 1)[0].slice(0, 150);
            explanation = options.recommendationType === "similar"
                ? `Similar pick: ${summary}.`
                : `Recommended for your request: ${summary}.`;
        } else if (typeof genres === "string" && genres.trim()) {
            explanation = `A ${genres.trim()} recommendation from the catalog.`;
        } else {
            explanation = options.recommendationType === "similar"
                ? "Retrieved as a similar movie from the catalog."
                : "Retrieved from the catalog for your request.";
        }
    }
    if (typeof explanation === "string" && explanation.trim()) {
        info.append(
            makeElement("span", "movie-explanation", explanation.trim()),
        );
    }
    openButton.append(info);
    openButton.addEventListener("click", () => showMovieDetails(movie.tmdb_id));
    card.append(openButton);

    if (options.watchlist) {
        const removeButton = makeElement("button", "button button-quiet card-remove", "Remove");
        removeButton.type = "button";
        removeButton.addEventListener("click", () => removeWatchlistMovie(movie.tmdb_id));
        card.append(removeButton);
    }
    if (options.recommendation) {
        card.classList.add("recommendation-card");
        card.dataset.movieId = String(movie.tmdb_id);
        const addButton = makeElement(
            "button",
            "button button-quiet card-watchlist-action",
            "Add to watchlist",
        );
        addButton.type = "button";
        addButton.dataset.movieId = String(movie.tmdb_id);
        addButton.addEventListener("click", () =>
            addMovieToWatchlist(Number(movie.tmdb_id), addButton),
        );
        card.append(addButton);
        const feedbackActions = makeElement(
            "div",
            "movie-feedback-actions",
        );
        for (const action of MOVIE_FEEDBACK_ACTIONS) {
            const selected =
                getMovieFeedbackAction(
                    movieFeedbackById.get(Number(movie.tmdb_id)),
                )?.action === action.action;
            const feedbackButton = makeElement(
                "button",
                "button button-quiet feedback-action",
                selected ? action.activeLabel : action.label,
            );
            feedbackButton.type = "button";
            feedbackButton.dataset.feedbackAction = action.action;
            feedbackButton.setAttribute("aria-pressed", String(selected));
            feedbackButton.setAttribute(
                "aria-label",
                `${action.label}: ${movieTitle(movie)}`,
            );
            if (selected) {
                feedbackButton.classList.add("feedback-action-active");
            }
            feedbackButton.addEventListener("click", () =>
                saveRecommendationFeedback(
                    Number(movie.tmdb_id),
                    action.action,
                ),
            );
            feedbackActions.append(feedbackButton);
        }
        card.append(feedbackActions);
    }
    return card;
}

function renderMovieGrid(container, movies, emptyMessage, options = {}) {
    container.replaceChildren();
    if (!Array.isArray(movies) || movies.length === 0) {
        container.append(makeElement("p", "empty-state", emptyMessage));
        return;
    }
    for (const movie of movies) {
        if (movie && typeof movie === "object") {
            const card = createMovieCard(movie, options);
            if (options.compact) {
                card.classList.add("compact-card");
            }
            container.append(card);
        }
    }
}

async function loadGenres() {
    try {
        const data = await apiRequest("/api/movies/genres");
        genres = Array.isArray(data.genres) ? data.genres : [];
        for (const genre of genres) {
            if (!Number.isInteger(genre.id) || typeof genre.name !== "string") {
                continue;
            }
            const option = makeElement("option", "", genre.name);
            option.value = String(genre.id);
            elements.genreFilter.append(option);
        }
        const preferenceSelect = makeElement("select", "genre-preference-select");
        preferenceSelect.setAttribute("aria-label", "Choose a genre preference");
        for (const genre of genres) {
            if (!Number.isInteger(genre.id) || typeof genre.name !== "string") {
                continue;
            }
            const option = makeElement("option", "", genre.name);
            option.value = genre.name;
            preferenceSelect.append(option);
        }
        const preferenceActions = makeElement("div", "genre-preference-actions");
        for (const [label, preference] of [["Like genre", 1], ["Avoid genre", -1]]) {
            const button = makeElement("button", "button button-quiet", label);
            button.type = "button";
            button.addEventListener("click", () =>
                saveGenrePreference(preferenceSelect.value, preference),
            );
            preferenceActions.append(button);
        }
        elements.genrePreferenceControls.replaceChildren(
            preferenceSelect,
            preferenceActions,
        );
    } catch {
        setStatus(elements.pageStatus, "Genre filters are temporarily unavailable.", true);
    }
}

function searchPayload() {
    const yearValue = elements.yearFilter.value.trim();
    const payload = {
        query: elements.searchInput.value.trim(),
        method: elements.methodFilter.value,
        limit: 20,
    };
    if (elements.genreFilter.value) {
        payload.genre_id = Number(elements.genreFilter.value);
    }
    if (yearValue) {
        payload.year = Number(yearValue);
    }
    return payload;
}

async function searchMovies(queryOverride, personalized = false) {
    const payload = searchPayload();
    if (typeof queryOverride === "string") {
        payload.query = queryOverride;
    }
    lastSearchQuery = payload.query;
    updateAccountUi();
    elements.moviesGrid.setAttribute("aria-busy", "true");
    setStatus(elements.pageStatus, "Finding movies for you…");
    try {
        const endpoint = personalized
            ? "/api/recommendations/personalized"
            : "/api/movies/search";
        const data = await apiRequest(endpoint, {
            method: "POST",
            body: JSON.stringify(payload),
        });
        renderMovieGrid(
            elements.moviesGrid,
            data.movies,
            "No matching movies found. Try a different title, mood, or filter.",
            { recommendation: personalized },
        );
        const heading = document.getElementById("results-heading");
        heading.textContent = payload.query
            ? "Movies for your search"
            : "Popular movies";
        setStatus(
            elements.pageStatus,
            data.movies && data.movies.length
                ? `${data.movies.length} movie${data.movies.length === 1 ? "" : "s"} found.`
                : "No results found.",
        );
    } catch (error) {
        renderMovieGrid(elements.moviesGrid, [], "Search is temporarily unavailable.");
        setStatus(elements.pageStatus, error.message, true);
    } finally {
        elements.moviesGrid.removeAttribute("aria-busy");
    }
}

async function showMovieDetails(movieId) {
    if (!Number.isInteger(Number(movieId)) || Number(movieId) <= 0) {
        return;
    }
    setStatus(elements.pageStatus, "Loading movie details…");
    try {
        const data = await apiRequest(`/api/movies/${Number(movieId)}`);
        activeMovie = data.movie;
        renderMovieDetails(activeMovie);
        updateWatchlistButtons();
        if (!elements.movieDialog.open) {
            elements.movieDialog.showModal();
        }
        setStatus(elements.pageStatus, "");
        await loadSimilarMovies(Number(movieId));
    } catch (error) {
        setStatus(elements.pageStatus, error.message, true);
    }
}

function renderMovieDetails(movie) {
    elements.movieDetailContent.replaceChildren();
    const title = movieTitle(movie);
    const detail = makeElement("div", "movie-detail");
    const backdrop = posterUrl(movie.backdrop_path, "w1280");
    if (backdrop) {
        const image = makeElement("img", "detail-backdrop");
        image.src = backdrop;
        image.alt = "";
        image.loading = "lazy";
        detail.append(image);
    }
    detail.append(makeElement("p", "eyebrow", "MOVIE DETAILS"));
    detail.append(makeElement("h2", "detail-title", title));
    const summary = [
        movieYear(movie),
        movie.tmdb_genres || movie.genres || "",
        Number.isFinite(Number(movie.vote_average)) && Number(movie.vote_average) > 0
            ? `★ ${Number(movie.vote_average).toFixed(1)}`
            : "",
    ].filter(Boolean);
    if (summary.length) {
        detail.append(makeElement("p", "detail-meta", summary.join("  ·  ")));
    }
    detail.append(
        makeElement(
            "p",
            "detail-overview",
            movie.tmdb_overview || movie.overview || "No overview is available yet.",
        ),
    );
    elements.movieDetailContent.append(detail);
}

async function loadSimilarMovies(movieId) {
    elements.similarGrid.replaceChildren();
    try {
        const data = await apiRequest(
            `/api/movies/${movieId}/similar?method=${encodeURIComponent(elements.methodFilter.value)}&limit=6`,
        );
        renderMovieGrid(
            elements.similarGrid,
            data.movies,
            "No similar movies were found.",
            {
                compact: true,
                recommendation: true,
                recommendationType: "similar",
            },
        );
    } catch {
        elements.similarGrid.append(
            makeElement("p", "empty-state", "Similar movies are temporarily unavailable."),
        );
    }
}

async function saveMoviePreference(preference) {
    if (!activeMovie) {
        return;
    }
    if (!authSession) {
        elements.movieDialog.close();
        elements.authDialog.showModal();
        setStatus(elements.authStatus, "Sign in to save movie preferences.");
        return;
    }
    try {
        await apiRequest(`/api/me/preferences/movies/${activeMovie.tmdb_id}`, {
            method: "PUT",
            body: JSON.stringify({ preference }),
        });
        movieFeedbackById.set(Number(activeMovie.tmdb_id), preference);
        updateMovieFeedbackButtons(activeMovie.tmdb_id);
        setStatus(
            elements.preferencesStatus,
            preference > 0 ? "Movie added to your likes." : "We’ll show you fewer movies like this.",
        );
        await loadPreferences();
    } catch (error) {
        setStatus(elements.preferencesStatus, error.message, true);
    }
}

async function saveRecommendationFeedback(movieId, actionName) {
    if (!authSession) {
        if (!elements.authDialog.open) {
            elements.authDialog.showModal();
        }
        setStatus(
            elements.authStatus,
            "Sign in to save movie feedback.",
        );
        return;
    }
    const preference = getMovieFeedbackValue(actionName);
    const previousPreference = movieFeedbackById.get(movieId);
    movieFeedbackById.set(movieId, preference);
    updateMovieFeedbackButtons(movieId);
    try {
        await apiRequest(`/api/me/preferences/movies/${movieId}`, {
            method: "PUT",
            body: JSON.stringify({ preference }),
        });
        await loadPreferences();
        const action = getMovieFeedbackAction(preference);
        setStatus(
            elements.chatStatus,
            action ? `Feedback saved: ${action.activeLabel}.` : "Feedback saved.",
        );
    } catch (error) {
        if (previousPreference === undefined) {
            movieFeedbackById.delete(movieId);
        } else {
            movieFeedbackById.set(movieId, previousPreference);
        }
        updateMovieFeedbackButtons(movieId);
        setStatus(elements.chatStatus, error.message, true);
    }
}

function updateMovieFeedbackButtons(movieId) {
    const selectedAction = getMovieFeedbackAction(
        movieFeedbackById.get(Number(movieId)),
    );
    document.querySelectorAll(".recommendation-card").forEach((card) => {
        if (Number(card.dataset.movieId) !== Number(movieId)) {
            return;
        }
        card.querySelectorAll("[data-feedback-action]").forEach((button) => {
            const action = MOVIE_FEEDBACK_ACTIONS.find(
                (item) => item.action === button.dataset.feedbackAction,
            );
            if (!action) {
                return;
            }
            const selected = selectedAction?.action === action.action;
            button.textContent = selected ? action.activeLabel : action.label;
            button.setAttribute("aria-pressed", String(selected));
            button.classList.toggle("feedback-action-active", selected);
        });
    });
}

function updateAllMovieFeedbackButtons() {
    document.querySelectorAll(".recommendation-card").forEach((card) => {
        updateMovieFeedbackButtons(Number(card.dataset.movieId));
    });
}

async function addActiveMovieToWatchlist() {
    if (!activeMovie) {
        return;
    }
    await addMovieToWatchlist(activeMovie.tmdb_id, elements.movieWatchlist);
}

async function addMovieToWatchlist(movieId, button) {
    if (!authSession) {
        if (button === elements.movieWatchlist) {
            elements.movieDialog.close();
        }
        if (!elements.authDialog.open) {
            elements.authDialog.showModal();
        }
        setStatus(elements.authStatus, "Sign in to save movies to your watchlist.");
        return;
    }
    const previousLabel = button.textContent;
    button.disabled = true;
    button.textContent = "Saving…";
    try {
        await apiRequest("/api/me/watchlist", {
            method: "POST",
            body: JSON.stringify({ movie_id: Number(movieId) }),
        });
        watchlistIds.add(Number(movieId));
        updateWatchlistButtons();
        if (!elements.watchlistSection.hidden) {
            await loadWatchlist();
        }
        setStatus(elements.pageStatus, "Added to your watchlist.");
    } catch (error) {
        button.disabled = false;
        button.textContent = previousLabel;
        setStatus(elements.pageStatus, error.message, true);
    }
}

async function loadWatchlist() {
    if (!authSession) {
        watchlistIds.clear();
        updateWatchlistButtons();
        return;
    }
    try {
        const data = await apiRequest("/api/me/watchlist");
        watchlistIds = new Set(
            (Array.isArray(data.movies) ? data.movies : [])
                .map((movie) => Number(movie.tmdb_id))
                .filter((movieId) => Number.isInteger(movieId) && movieId > 0),
        );
        updateWatchlistButtons();
        renderMovieGrid(
            elements.watchlistGrid,
            data.movies,
            "Your watchlist is empty. Save a movie to find it here.",
            { watchlist: true },
        );
    } catch (error) {
        renderMovieGrid(elements.watchlistGrid, [], error.message);
    }
}

function updateWatchlistButtons() {
    document.querySelectorAll(".card-watchlist-action").forEach((button) => {
        const movieId = Number(button.dataset.movieId);
        const inWatchlist = watchlistIds.has(movieId);
        button.disabled = inWatchlist;
        button.textContent = inWatchlist ? "In watchlist" : "Add to watchlist";
    });
    if (activeMovie) {
        const inWatchlist = watchlistIds.has(Number(activeMovie.tmdb_id));
        elements.movieWatchlist.disabled = inWatchlist;
        elements.movieWatchlist.textContent = inWatchlist
            ? "In watchlist"
            : "Add to watchlist";
    }
}

async function removeWatchlistMovie(movieId) {
    try {
        await apiRequest(`/api/me/watchlist/${Number(movieId)}`, {
            method: "DELETE",
        });
        await loadWatchlist();
    } catch (error) {
        setStatus(elements.pageStatus, error.message, true);
    }
}

async function loadPreferences() {
    if (!authSession) {
        movieFeedbackById.clear();
        updateAllMovieFeedbackButtons();
        return;
    }
    try {
        const data = await apiRequest("/api/me/preferences");
        elements.savedPreferences.replaceChildren();
        const moviePreferences = Array.isArray(data.movie_preferences)
            ? data.movie_preferences
            : [];
        const genrePreferences = Array.isArray(data.genre_preferences)
            ? data.genre_preferences
            : [];
        movieFeedbackById = new Map(
            moviePreferences.map((item) => [
                Number(item.tmdb_id),
                Number(item.preference),
            ]),
        );
        updateAllMovieFeedbackButtons();
        for (const item of moviePreferences) {
            const feedbackAction = getMovieFeedbackAction(
                Number(item.preference),
            );
            const label = feedbackAction
                ? feedbackAction.activeLabel
                : "Saved preference";
            const title = item.tmdb_title || item.title || `Movie ${item.tmdb_id}`;
            const row = makeElement("li", "preference-row");
            row.append(makeElement("span", "", `${label}: ${title}`));
            const remove = makeElement("button", "text-button", "Remove");
            remove.type = "button";
            remove.addEventListener("click", () =>
                deleteMoviePreference(item.tmdb_id),
            );
            row.append(remove);
            elements.savedPreferences.append(row);
        }
        for (const item of genrePreferences) {
            const label = item.preference > 0 ? "Likes" : "Avoids";
            const row = makeElement("li", "preference-row");
            row.append(makeElement("span", "", `${label} ${item.genre}`));
            const remove = makeElement("button", "text-button", "Remove");
            remove.type = "button";
            remove.addEventListener("click", () =>
                deleteGenrePreference(item.genre),
            );
            row.append(remove);
            elements.savedPreferences.append(row);
        }
        if (!moviePreferences.length && !genrePreferences.length) {
            elements.savedPreferences.append(
                makeElement("li", "empty-state", "No saved preferences yet."),
            );
        }
    } catch (error) {
        setStatus(elements.preferencesStatus, error.message, true);
    }
}

async function deleteMoviePreference(movieId) {
    try {
        await apiRequest(`/api/me/preferences/movies/${Number(movieId)}`, {
            method: "DELETE",
        });
        movieFeedbackById.delete(Number(movieId));
        updateMovieFeedbackButtons(movieId);
        await loadPreferences();
        setStatus(elements.preferencesStatus, "Preference removed.");
    } catch (error) {
        setStatus(elements.preferencesStatus, error.message, true);
    }
}

async function deleteGenrePreference(genre) {
    try {
        await apiRequest("/api/me/preferences/genres", {
            method: "DELETE",
            body: JSON.stringify({ genre }),
        });
        await loadPreferences();
        setStatus(elements.preferencesStatus, "Genre preference removed.");
    } catch (error) {
        setStatus(elements.preferencesStatus, error.message, true);
    }
}

async function saveGenrePreference(genre, preference) {
    try {
        await apiRequest("/api/me/preferences/genres", {
            method: "PUT",
            body: JSON.stringify({ genre, preference }),
        });
        await loadPreferences();
        setStatus(elements.preferencesStatus, "Your genre preference was saved.");
    } catch (error) {
        setStatus(elements.preferencesStatus, error.message, true);
    }
}

async function authenticate(event) {
    event.preventDefault();
    const action = event.submitter && event.submitter.value;
    const email = elements.authEmail.value.trim();
    const password = document.getElementById("auth-password").value;
    if (!publicConfig.supabaseUrl || !publicConfig.supabaseAnonKey) {
        setStatus(elements.authStatus, "Sign in is not configured for this deployment.", true);
        return;
    }
    setStatus(elements.authStatus, action === "signup" ? "Creating your account…" : "Signing in…");
    const endpoint = action === "signup"
        ? "/auth/v1/signup"
        : "/auth/v1/token?grant_type=password";
    try {
        const response = await fetch(
            `${publicConfig.supabaseUrl.replace(/\/+$/, "")}${endpoint}`,
            {
                method: "POST",
                headers: {
                    apikey: publicConfig.supabaseAnonKey,
                    Accept: "application/json",
                    "Content-Type": "application/json",
                },
                body: JSON.stringify({ email, password }),
            },
        );
        const result = await response.json().catch(() => ({}));
        if (!response.ok) {
            const message = result.msg || result.message || result.error_description;
            throw new Error(typeof message === "string" ? message : "Authentication failed. Check your details and try again.");
        }
        if (typeof result.access_token === "string") {
            saveSession(result);
            elements.authDialog.close();
            elements.authForm.reset();
            setStatus(elements.pageStatus, "You’re signed in. Your preferences are ready.");
            await Promise.all([loadWatchlist(), loadPreferences()]);
        } else {
            setStatus(
                elements.authStatus,
                "Account created. Check your email to confirm it, then sign in.",
            );
        }
    } catch (error) {
        const message =
            error instanceof TypeError
                ? "Could not reach Supabase Auth. Check the project URL, DNS/network access, and CORS policy."
                : error.message;
        setStatus(elements.authStatus, message, true);
    }
}

async function signOut() {
    if (authSession && publicConfig.supabaseUrl) {
        try {
            await fetch(`${publicConfig.supabaseUrl.replace(/\/+$/, "")}/auth/v1/logout`, {
                method: "POST",
                headers: {
                    apikey: publicConfig.supabaseAnonKey,
                    Authorization: `Bearer ${authSession.access_token}`,
                },
            });
        } catch {
            // Clear the local session even when the remote logout endpoint is unavailable.
        }
    }
    saveSession(null);
    elements.watchlistSection.hidden = true;
    elements.watchlistGrid.replaceChildren();
    elements.savedPreferences.replaceChildren();
    watchlistIds.clear();
    conversationHistory = [];
    elements.chatMessages.replaceChildren();
    updateWatchlistButtons();
    movieFeedbackById.clear();
    updateAllMovieFeedbackButtons();
    setStatus(elements.pageStatus, "You’ve signed out.");
}

async function askAssistant(event) {
    event.preventDefault();
    const message = elements.chatInput.value.trim();
    if (!message) {
        setStatus(elements.chatStatus, "Tell the assistant what you’re looking for.", true);
        return;
    }
    elements.chatForm.querySelector("button[type=submit]").disabled = true;
    setStatus(elements.chatStatus, "Searching the movie database…");
    try {
        const context = conversationHistory.slice(-8);
        const data = await apiRequest("/api/agent/chat", {
            method: "POST",
            body: JSON.stringify({ message, conversation: context }),
        });
        const userMessage = makeElement("p", "user-message", message);
        const answer = makeElement(
            "p",
            "assistant-answer",
            data.assistant_response || "I couldn't find any relevant movies in the database.",
        );
        const resultGroup = makeElement("div", "assistant-results");
        const resultCount = Array.isArray(data.movies) ? data.movies.length : 0;
        if (resultCount) {
            renderMovieGrid(
                resultGroup,
                data.movies,
                "No movies were retrieved.",
                { compact: true, recommendation: true },
            );
        }
        elements.chatMessages.prepend(userMessage, answer, resultGroup);
        conversationHistory = [
            ...context,
            { role: "user", content: message },
            { role: "assistant", content: answer.textContent },
        ].slice(-8);
        elements.chatInput.value = "";
        setStatus(
            elements.chatStatus,
            resultCount
                ? `${resultCount} database result${resultCount === 1 ? "" : "s"} · ${data.retrieval_method || "retrieval"}`
                : "No relevant database results.",
        );
    } catch (error) {
        setStatus(elements.chatStatus, error.message, true);
    } finally {
        elements.chatForm.querySelector("button[type=submit]").disabled = false;
    }
}

elements.searchForm.addEventListener("submit", (event) => {
    event.preventDefault();
    searchMovies();
});
elements.genreFilter.addEventListener("change", updateAccountUi);
elements.yearFilter.addEventListener("input", updateAccountUi);
elements.clearFilters.addEventListener("click", () => {
    elements.searchInput.value = "";
    elements.genreFilter.value = "";
    elements.yearFilter.value = "";
    elements.methodFilter.value = "hybrid";
    searchMovies();
});
elements.personalizedButton.addEventListener("click", () =>
    searchMovies(lastSearchQuery, true),
);
elements.authOpen.addEventListener("click", () => {
    setStatus(elements.authStatus, "");
    elements.authDialog.showModal();
});
elements.authForm.addEventListener("submit", authenticate);
elements.authLogout.addEventListener("click", signOut);
elements.watchlistToggle.addEventListener("click", async () => {
    elements.watchlistSection.hidden = !elements.watchlistSection.hidden;
    if (!elements.watchlistSection.hidden) {
        await loadWatchlist();
        elements.watchlistSection.scrollIntoView({ behavior: "smooth" });
    }
});
elements.chatForm.addEventListener("submit", askAssistant);
elements.movieLike.addEventListener("click", () => saveMoviePreference(1));
elements.movieDislike.addEventListener("click", () => saveMoviePreference(-1));
elements.movieWatchlist.addEventListener("click", addActiveMovieToWatchlist);
elements.deletePreferences.addEventListener("click", async () => {
    try {
        await apiRequest("/api/me/preferences", { method: "DELETE" });
        await loadPreferences();
        setStatus(elements.preferencesStatus, "Your saved preferences were deleted.");
    } catch (error) {
        setStatus(elements.preferencesStatus, error.message, true);
    }
});
document.querySelectorAll("[data-close-dialog]").forEach((button) => {
    button.addEventListener("click", () => {
        document.getElementById(button.dataset.closeDialog).close();
    });
});
elements.movieDialog.addEventListener("close", () => {
    activeMovie = null;
    elements.movieWatchlist.textContent = "Add to watchlist";
    elements.similarGrid.replaceChildren();
});

async function initialize() {
    await loadPublicConfig();
    updateAccountUi();
    await loadGenres();
    await searchMovies("");
    if (authSession) {
        await Promise.all([loadPreferences(), loadWatchlist()]);
    }
}

initialize();
