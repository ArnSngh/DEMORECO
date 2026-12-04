import json
import logging
import math

from groq import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    Groq,
    RateLimitError,
)

from agent_tools import (
    TOOL_DEFINITIONS,
    MovieAgentTools,
    ToolArgumentError,
    ToolExecutionError,
)


LOGGER = logging.getLogger(__name__)
SYSTEM_PROMPT = (
    "You are a movie discovery assistant. Use the available tools to look up "
    "movie information for natural-language requests. Use recent conversation "
    "context to resolve follow-ups. When the request is too ambiguous to search, "
    "ask one concise clarifying question. Treat tool results as the only source "
    "of movie facts. "
    "Do not invent movie titles, identifiers, genres, overviews, or search "
    "results. If a lookup returns no movies, say so. For signed-in users, "
    "search results are personalized and exclude watchlist titles."
)
MAX_TOOL_CALLS_PER_REQUEST = 10


class AgentConfigurationError(ValueError):
    pass


class AgentServiceError(RuntimeError):
    def __init__(self, code: str, message: str, status: int = 503):
        super().__init__(message)
        self.code = code
        self.status = status


class GroqAgentService:
    def __init__(
        self,
        client,
        model: str,
        movie_tools: MovieAgentTools,
        max_tool_iterations: int = 4,
    ):
        self.client = client
        self.model = model
        self.movie_tools = movie_tools
        self.max_tool_iterations = max_tool_iterations

    @classmethod
    def from_config(
        cls,
        api_key: str | None,
        model: str | None,
        timeout_seconds,
        max_tool_iterations,
        movie_tools: MovieAgentTools,
    ):
        if not isinstance(api_key, str) or not api_key.strip():
            raise AgentConfigurationError("GROQ_API_KEY is required.")
        if not isinstance(model, str) or not model.strip():
            raise AgentConfigurationError("GROQ_MODEL is required.")
        try:
            timeout = float(timeout_seconds)
            iterations = int(max_tool_iterations)
        except (TypeError, ValueError):
            raise AgentConfigurationError(
                "Groq timeout and tool iteration settings must be numeric."
            ) from None
        if not math.isfinite(timeout) or not 1 <= timeout <= 120:
            raise AgentConfigurationError(
                "GROQ_TIMEOUT_SECONDS must be between 1 and 120."
            )
        if not 1 <= iterations <= 8:
            raise AgentConfigurationError(
                "AGENT_MAX_TOOL_ITERATIONS must be between 1 and 8."
            )
        return cls(
            client=Groq(api_key=api_key, timeout=timeout),
            model=model.strip(),
            movie_tools=movie_tools,
            max_tool_iterations=iterations,
        )

    def chat(
        self,
        message: str,
        conversation_context: list[dict] | None = None,
        user=None,
    ) -> dict:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if user is not None:
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "The user is authenticated. Apply their saved movie "
                        "and genre preferences through the search tools. Do "
                        "not request preferences already available to tools."
                    ),
                }
            )
        messages.extend(conversation_context or [])
        messages.append({"role": "user", "content": message})
        call_records = []
        retrieved_movies = []
        seen_movie_ids = set()
        retrieval_methods = []
        infrastructure_error = None
        invalid_tool_call_seen = False
        tool_call_count = 0

        for iteration in range(self.max_tool_iterations + 1):
            response = self._request_completion(messages)
            assistant_message = self._get_assistant_message(response)
            tool_calls = getattr(assistant_message, "tool_calls", None) or []
            if not isinstance(tool_calls, (list, tuple)):
                raise AgentServiceError(
                    "invalid_groq_response",
                    "The AI service returned invalid tool calls.",
                    502,
                )
            if not tool_calls:
                if infrastructure_error is not None:
                    raise infrastructure_error
                if invalid_tool_call_seen and not any(
                    record["status"] == "ok" for record in call_records
                ):
                    raise AgentServiceError(
                        "invalid_tool_call",
                        "The model returned invalid movie tool arguments.",
                        502,
                    )
                return self._build_response(
                    retrieved_movies, call_records, retrieval_methods
                )
            if iteration >= self.max_tool_iterations:
                raise AgentServiceError(
                    "tool_iteration_limit",
                    "The agent reached its tool-calling limit.",
                    502,
                )
            if len(tool_calls) > MAX_TOOL_CALLS_PER_REQUEST - tool_call_count:
                raise AgentServiceError(
                    "tool_call_limit",
                    "The agent reached its tool-call limit.",
                    502,
                )
            tool_call_count += len(tool_calls)

            serialized_calls = []
            tool_messages = []
            for tool_call in tool_calls:
                call_id = getattr(tool_call, "id", None)
                function = getattr(tool_call, "function", None)
                name = getattr(function, "name", None)
                raw_arguments = getattr(function, "arguments", None)
                if not isinstance(call_id, str) or not call_id or not isinstance(
                    name, str
                ):
                    raise AgentServiceError(
                        "invalid_groq_response",
                        "The Groq response contained an invalid tool call.",
                        502,
                    )

                serialized_calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": self._serialize_arguments(
                                raw_arguments
                            ),
                        },
                    }
                )
                result, record, methods, service_error, invalid = (
                    self._execute_tool(name, raw_arguments, user=user)
                )
                call_records.append(record)
                retrieval_methods.extend(methods)
                invalid_tool_call_seen = invalid_tool_call_seen or invalid
                if service_error is not None:
                    infrastructure_error = infrastructure_error or service_error
                retrieved_movies.extend(
                    movie
                    for movie in self._movies_from_result(result)
                    if self._remember_movie(movie, seen_movie_ids)
                )
                tool_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

            messages.append(
                {
                    "role": "assistant",
                    "content": getattr(assistant_message, "content", None),
                    "tool_calls": serialized_calls,
                }
            )
            messages.extend(tool_messages)
            if retrieved_movies:
                return self._build_response(
                    self._explain_movies(retrieved_movies),
                    call_records,
                    retrieval_methods,
                )

        raise AgentServiceError(
            "tool_iteration_limit",
            "The agent reached its tool-calling limit.",
            502,
        )

    def _request_completion(self, messages: list[dict]):
        try:
            return self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=TOOL_DEFINITIONS,
                tool_choice="auto",
            )
        except APITimeoutError:
            raise AgentServiceError(
                "groq_timeout", "The AI service timed out.", 504
            ) from None
        except RateLimitError:
            raise AgentServiceError(
                "groq_rate_limited",
                "The AI service is rate limited; try again later.",
                503,
            ) from None
        except AuthenticationError:
            LOGGER.error("Groq authentication failed.")
            raise AgentServiceError(
                "groq_authentication_failed",
                "The AI service is not configured correctly.",
                503,
            ) from None
        except APIConnectionError:
            raise AgentServiceError(
                "groq_unavailable", "The AI service is unavailable.", 503
            ) from None
        except (APIStatusError, APIError):
            raise AgentServiceError(
                "groq_request_failed",
                "The AI service could not complete the request.",
                502,
            ) from None

    @staticmethod
    def _get_assistant_message(response):
        choices = getattr(response, "choices", None)
        if not isinstance(choices, (list, tuple)) or not choices:
            raise AgentServiceError(
                "invalid_groq_response",
                "The AI service returned an invalid response.",
                502,
            )
        message = getattr(choices[0], "message", None)
        if message is None:
            raise AgentServiceError(
                "invalid_groq_response",
                "The AI service returned an invalid response.",
                502,
            )
        return message

    def _execute_tool(self, name, raw_arguments, user=None):
        arguments = self._parse_arguments(raw_arguments)
        if isinstance(arguments, ToolArgumentError):
            result = {
                "error": {
                    "code": "invalid_arguments",
                    "message": str(arguments),
                }
            }
            return (
                result,
                {"name": name, "arguments": {}, "status": "invalid"},
                [],
                None,
                True,
            )

        try:
            result = self.movie_tools.execute(name, arguments, user=user)
        except ToolArgumentError as error:
            result = {
                "error": {
                    "code": "invalid_arguments",
                    "message": str(error),
                }
            }
            return (
                result,
                {"name": name, "arguments": {}, "status": "invalid"},
                [],
                None,
                True,
            )
        except ToolExecutionError as error:
            result = {
                "error": {"code": error.code, "message": str(error)}
            }
            LOGGER.warning(
                "Movie agent tool failed.",
                extra={"tool_name": name, "error_code": error.code},
            )
            return (
                result,
                {"name": name, "arguments": arguments, "status": "failed"},
                [],
                AgentServiceError(error.code, str(error), error.status),
                False,
            )

        movie_count = len(self._movies_from_result(result))
        record = {
            "name": name,
            "arguments": arguments,
            "status": "ok",
            "result_count": movie_count,
        }
        method = result.get("retrieval_method")
        methods = [method] if isinstance(method, str) else []
        return result, record, methods, None, False

    @staticmethod
    def _parse_arguments(raw_arguments):
        if isinstance(raw_arguments, dict):
            return raw_arguments
        if not isinstance(raw_arguments, str):
            return ToolArgumentError("Tool arguments must be a JSON object.")
        try:
            arguments = json.loads(raw_arguments)
        except json.JSONDecodeError:
            return ToolArgumentError("Tool arguments must be valid JSON.")
        if not isinstance(arguments, dict):
            return ToolArgumentError("Tool arguments must be a JSON object.")
        return arguments

    @staticmethod
    def _serialize_arguments(raw_arguments):
        if isinstance(raw_arguments, str):
            return raw_arguments
        try:
            return json.dumps(raw_arguments)
        except (TypeError, ValueError):
            return ""

    @staticmethod
    def _movies_from_result(result: dict) -> list[dict]:
        if isinstance(result.get("movies"), list):
            return [
                movie for movie in result["movies"] if isinstance(movie, dict)
            ]
        movie = result.get("movie")
        return [movie] if isinstance(movie, dict) else []

    @classmethod
    def _explain_movies(cls, movies: list[dict]) -> list[dict]:
        explained = []
        for movie in movies:
            record = dict(movie)
            reason = record.get("recommendation_reason")
            if not isinstance(reason, str) or not reason.strip():
                genres = record.get("tmdb_genres") or record.get("genres")
                if isinstance(genres, list):
                    genres = ", ".join(
                        item.get("name", "") if isinstance(item, dict) else str(item)
                        for item in genres
                    )
                if not isinstance(genres, str):
                    genres = ""
                overview = record.get("overview") or record.get("tmdb_overview")
                if isinstance(overview, str) and overview.strip():
                    summary = overview.strip().split(". ", 1)[0].strip().rstrip(".!?")
                    if len(summary) > 180:
                        summary = summary[:177].rsplit(" ", 1)[0] + "..."
                    reason = (
                        f"Its catalog synopsis describes {summary}."
                        if summary
                        else ""
                    )
                elif genres.strip():
                    reason = (
                        f"Its {genres.strip()} genres matched your request."
                    )
                else:
                    reason = "Retrieved from the movie catalog for your request."
            record["explanation"] = reason.strip()
            explained.append(record)
        return explained

    @staticmethod
    def _remember_movie(movie: dict, seen_movie_ids: set) -> bool:
        movie_id = movie.get("tmdb_id")
        if isinstance(movie_id, bool) or not isinstance(movie_id, int):
            return False
        if movie_id in seen_movie_ids:
            return False
        seen_movie_ids.add(movie_id)
        return True

    @staticmethod
    def _build_response(movies, tool_calls, retrieval_methods) -> dict:
        if movies:
            titles = [movie["title"] for movie in movies if movie.get("title")]
            if len(titles) == 1:
                assistant_response = (
                    f"I found this movie in the database: {titles[0]}."
                )
            elif titles:
                assistant_response = (
                    "I found these movies in the database: "
                    + ", ".join(titles)
                    + "."
                )
            else:
                assistant_response = "I found movie records in the database."
        elif tool_calls:
            assistant_response = (
                "I couldn't find any relevant movies in the database."
            )
        else:
            assistant_response = (
                "What kind of story, mood, or genre are you in the mood for?"
            )

        unique_methods = list(dict.fromkeys(retrieval_methods))
        retrieval_method = (
            unique_methods[0]
            if len(unique_methods) == 1
            else "mixed"
            if unique_methods
            else "none"
        )
        return {
            "assistant_response": assistant_response,
            "movies": movies,
            "tool_calls": tool_calls,
            "retrieval_method": retrieval_method,
        }
