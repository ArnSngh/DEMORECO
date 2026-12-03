from dataclasses import dataclass, field
from uuid import UUID

import httpx


class AuthenticationError(RuntimeError):
    status_code = 401


class AuthenticationUnavailable(RuntimeError):
    status_code = 503


@dataclass(frozen=True)
class AuthenticatedUser:
    user_id: str
    access_token: str = field(repr=False, compare=False)


class SupabaseAuthVerifier:
    def __init__(
        self,
        supabase_url: str | None,
        anon_key: str | None,
        client=None,
        timeout_seconds: float = 5.0,
    ):
        self.supabase_url = (supabase_url or "").rstrip("/")
        self.anon_key = anon_key
        self.client = client or httpx.Client(timeout=timeout_seconds)

    @property
    def configured(self) -> bool:
        return bool(self.supabase_url and self.anon_key)

    def authenticate(self, authorization: str | None) -> AuthenticatedUser:
        if not self.configured:
            raise AuthenticationUnavailable(
                "Supabase authentication is not configured."
            )
        if not isinstance(authorization, str):
            raise AuthenticationError("A valid bearer token is required.")
        scheme, separator, token = authorization.partition(" ")
        token = token.strip()
        if (
            not separator
            or scheme.casefold() != "bearer"
            or not token
            or len(token) > 8192
        ):
            raise AuthenticationError("A valid bearer token is required.")

        try:
            response = self.client.get(
                f"{self.supabase_url}/auth/v1/user",
                headers={
                    "apikey": self.anon_key,
                    "Authorization": f"Bearer {token}",
                },
            )
        except httpx.TimeoutException:
            raise AuthenticationUnavailable(
                "Supabase authentication is temporarily unavailable."
            ) from None
        except httpx.RequestError:
            raise AuthenticationUnavailable(
                "Supabase authentication is temporarily unavailable."
            ) from None

        if response.status_code in {401, 403}:
            raise AuthenticationError("The bearer token is invalid or expired.")
        if response.status_code >= 500:
            raise AuthenticationUnavailable(
                "Supabase authentication is temporarily unavailable."
            )
        if response.status_code >= 400:
            raise AuthenticationUnavailable(
                "Supabase authentication could not verify the request."
            )

        try:
            payload = response.json()
            user_id = str(UUID(str(payload["id"])))
        except (ValueError, KeyError, TypeError):
            raise AuthenticationUnavailable(
                "Supabase authentication returned an invalid user record."
            ) from None
        return AuthenticatedUser(user_id=user_id, access_token=token)
