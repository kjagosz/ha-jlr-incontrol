"""The emailed-code sign-in, step by step.

This is the most fragile code in the integration and the source of most of the
bug reports: it drives someone else's ForgeRock journey, whose shape can change
without notice, and every failure costs the user a one-time code to retry. It
was also the least covered module in the package.
"""

from __future__ import annotations

import base64
import hashlib
from typing import Any

import aiohttp
import pytest
from fakes import FakeResponse, FakeSession
from jlr.auth import (
    STAGE_OTP_COLLECT,
    JlrInvalidCode,
    JlrLogin,
    JlrLoginError,
    JlrPasskeyRejected,
    JlrSessionExpired,
    JlrSignInRefused,
    _callback_name,
    _pkce,
    _set,
)
from jlr.const import AUTHENTICATE_URL, REGISTER_PASSKEY_URL, SESSION_COOKIE
from jlr.passkey import b64url, b64url_decode, create_credential

PASSWORD = "hunter2-and-then-some"


@pytest.fixture
async def login(hass):
    # A real session now, created through Home Assistant so its lifetime is
    # Home Assistant's — which is the whole point of the change.
    client = JlrLogin(hass, "someone@example.com")
    try:
        yield client
    finally:
        await client.async_close()


def callback(kind: str, name: str | None = None, value: object = "") -> dict:
    made: dict = {"type": kind, "input": [{"name": "IDToken1", "value": value}]}
    if name is not None:
        made["output"] = [{"name": "id", "value": name}]
    return made


def answered(step: dict) -> list:
    return [item["input"][0]["value"] for item in step["callbacks"]]


class TestPkce:
    def test_the_challenge_is_the_verifier_hashed(self) -> None:
        # If these ever stop matching, the token exchange is refused and the
        # user has spent a code to find out.
        verifier, challenge = _pkce()
        digest = hashlib.sha256(verifier.encode()).digest()
        assert challenge == base64.urlsafe_b64encode(digest).decode().rstrip("=")

    def test_each_login_gets_its_own(self) -> None:
        assert _pkce()[0] != _pkce()[0]


class TestAnsweringCallbacks:
    def test_the_password_step_is_filled(self, login) -> None:
        step = {"stage": "Password", "callbacks": [callback("PasswordCallback")]}
        login._fill(step, PASSWORD)
        assert answered(step) == [PASSWORD]

    def test_the_username_step_is_filled(self, login) -> None:
        step = {
            "stage": "Username",
            "callbacks": [callback("ValidatedCreateUsernameCallback")],
        }
        login._fill(step, PASSWORD)
        assert answered(step) == ["someone@example.com"]

    def test_local_sign_in_is_chosen_over_a_social_provider(self, login) -> None:
        step = {"stage": "IdP", "callbacks": [callback("SelectIdPCallback")]}
        login._fill(step, PASSWORD)
        assert answered(step) == ["localAuthentication"]

    def test_the_passkey_prompt_is_declined(self, login) -> None:
        # "unsupported" is what the app sends when the user dismisses it, and
        # it is what drops the journey to the password step.
        step = {
            "stage": "WebAuthn",
            "callbacks": [callback("HiddenValueCallback", "webauthn_data")],
        }
        login._fill(step, PASSWORD)
        assert answered(step) == ["unsupported"]

    @pytest.mark.parametrize("kind", ["ChoiceCallback", "ConfirmationCallback"])
    def test_a_choice_takes_the_first_option(self, login, kind: str) -> None:
        step = {"stage": "Choice", "callbacks": [callback(kind)]}
        login._fill(step, PASSWORD)
        assert answered(step) == [0]

    def test_informational_text_is_posted_back_untouched(self, login) -> None:
        step = {
            "stage": "Info",
            "callbacks": [
                callback("TextOutputCallback", value="check your email"),
                callback("PasswordCallback"),
            ],
        }
        login._fill(step, PASSWORD)
        assert answered(step) == ["check your email", PASSWORD]

    def test_a_callback_we_do_not_know_is_left_alone(self, login) -> None:
        step = {
            "stage": "Odd",
            "callbacks": [
                callback("SomethingNew", value="leave me"),
                callback("PasswordCallback"),
            ],
        }
        login._fill(step, PASSWORD)
        assert answered(step) == ["leave me", PASSWORD]

    def test_a_step_asking_nothing_at_all_is_a_dead_end(self, login) -> None:
        with pytest.raises(JlrLoginError, match="stalled"):
            login._fill({"stage": "Empty", "callbacks": []}, PASSWORD)

    def test_a_code_step_with_nowhere_to_put_the_code_is_an_error(self, login) -> None:
        with pytest.raises(JlrLoginError, match="verification code"):
            login._set_password_callback(
                {"callbacks": [callback("ChoiceCallback")]},
                "482913",
                what=("verification code"),
            )

    def test_a_callback_with_no_name_is_still_readable(self) -> None:
        assert _callback_name({"type": "HiddenValueCallback"}) == ""

    def test_setting_a_value_on_a_callback_with_no_input_is_harmless(self) -> None:
        _set({"type": "PasswordCallback"}, "x")


class TestReachingTheCode:
    """async_begin, with the network replaced by a scripted journey."""

    def script(self, login: JlrLogin, steps: list[dict]) -> list[dict]:
        posted: list[dict] = []

        async def seed() -> None:
            return None

        async def authenticate(payload: dict) -> dict:
            posted.append(payload)
            return steps.pop(0)

        login._async_seed_authorize = seed
        login._async_authenticate = authenticate
        return posted

    async def test_it_stops_at_the_code_collector(self, login) -> None:
        self.script(
            login,
            [
                {"stage": "Password", "callbacks": [callback("PasswordCallback")]},
                {
                    "stage": STAGE_OTP_COLLECT,
                    "callbacks": [callback("PasswordCallback")],
                },
            ],
        )
        await login.async_begin(PASSWORD)
        assert login._callbacks["stage"] == STAGE_OTP_COLLECT

    async def test_an_account_with_no_code_finishes_early(self, login) -> None:
        # Not every account is enrolled in the emailed-code journey.
        self.script(login, [{"tokenId": "a-session", "callbacks": []}])
        await login.async_begin(PASSWORD)
        assert login._callbacks["tokenId"] == "a-session"

    async def test_a_journey_that_never_arrives_is_reported(self, login) -> None:
        # Rather than looping forever against JLR's servers.
        self.script(
            login,
            [{"stage": "Password", "callbacks": [callback("PasswordCallback")]}] * 50,
        )
        with pytest.raises(JlrLoginError, match="did not reach the verification"):
            await login.async_begin(PASSWORD)

    async def test_the_password_is_actually_sent(self, login) -> None:
        posted = self.script(
            login,
            [
                {"stage": "Password", "callbacks": [callback("PasswordCallback")]},
                {"stage": STAGE_OTP_COLLECT, "callbacks": []},
            ],
        )
        await login.async_begin(PASSWORD)
        assert answered(posted[-1]) == [PASSWORD]


class TestSubmittingTheCode:
    async def test_submitting_before_starting_is_refused(self, login) -> None:
        with pytest.raises(JlrLoginError, match="not started"):
            await login.async_complete("482913")

    async def test_a_wrong_code_can_be_retyped(self, login) -> None:
        # The journey re-presents the same collector rather than erroring, so
        # "still asking" is how a rejected code looks.
        login._callbacks = {
            "stage": STAGE_OTP_COLLECT,
            "callbacks": [callback("PasswordCallback")],
        }

        async def authenticate(payload: dict) -> dict:
            return {"stage": STAGE_OTP_COLLECT, "callbacks": payload["callbacks"]}

        login._async_authenticate = authenticate
        with pytest.raises(JlrInvalidCode):
            await login.async_complete("000000")
        # Still alive: the user gets another go without a fresh code.
        assert login._callbacks["stage"] == STAGE_OTP_COLLECT

    async def test_a_journey_that_moved_elsewhere_is_a_dead_session(
        self, login
    ) -> None:
        login._callbacks = {
            "stage": STAGE_OTP_COLLECT,
            "callbacks": [callback("PasswordCallback")],
        }

        async def authenticate(payload: dict) -> dict:
            return {"stage": "Username", "callbacks": []}

        login._async_authenticate = authenticate
        with pytest.raises(JlrSessionExpired):
            await login.async_complete("482913")

    async def test_a_good_code_is_traded_for_tokens(self, login) -> None:
        login._callbacks = {
            "stage": STAGE_OTP_COLLECT,
            "callbacks": [callback("PasswordCallback")],
        }

        async def authenticate(payload: dict) -> dict:
            return {"tokenId": "an-am-session"}

        async def authorize(token_id: str) -> str:
            assert token_id == "an-am-session"
            return "an-auth-code"

        async def exchange(code: str) -> dict:
            assert code == "an-auth-code"
            return {"access_token": "a", "refresh_token": "b"}

        login._async_authenticate = authenticate
        login._async_authorize = authorize
        login._async_exchange = exchange

        assert await login.async_complete("482913") == {
            "access_token": "a",
            "refresh_token": "b",
        }
        # Kept because it is also the SSOSession cookie value.
        assert login._token_id == "an-am-session"


def unstarted(status: int, payload, text: str = "") -> JlrLogin:
    """A login with a scripted reply and no real session.

    Built without __init__ on purpose: that opens an aiohttp session, and
    swapping it out afterwards leaks the original — which this suite treats
    as an error, correctly.
    """
    made = JlrLogin.__new__(JlrLogin)
    made._stage = "start"
    made._session = FakeSession(FakeResponse(status, payload, text=text))
    return made


class TestWhatJlrSendsBack:
    """_async_authenticate's mapping of a reply to an exception."""

    async def test_a_step_is_returned_and_remembered(self) -> None:
        login = unstarted(200, {"stage": "Password", "callbacks": []})
        assert (await login._async_authenticate({}))["stage"] == "Password"
        assert login._stage == "Password"

    async def test_bad_credentials_are_not_a_dead_session(self) -> None:
        login = unstarted(401, {"message": "Authentication Failed"})
        with pytest.raises(JlrLoginError) as raised:
            await login._async_authenticate({})
        assert not isinstance(raised.value, JlrSessionExpired)
        # Its own type: after a passkey assertion this is the verdict on it.
        assert isinstance(raised.value, JlrSignInRefused)

    @pytest.mark.parametrize(
        "message", ["Session has timed out", "Login session expired"]
    )
    async def test_a_lapsed_session_says_so(self, message: str) -> None:
        # It has to be told apart from a bad password: one means retype the
        # code, the other means start again from the beginning.
        login = unstarted(401, {"message": message})
        with pytest.raises(JlrSessionExpired):
            await login._async_authenticate({})

    async def test_a_body_that_is_not_json_is_reported_with_its_text(self) -> None:
        login = unstarted(503, ValueError("not json"), text="<html>down</html>")
        with pytest.raises(JlrLoginError, match="non-JSON"):
            await login._async_authenticate({})

    async def test_any_other_status_carries_the_step_it_failed_at(self) -> None:
        login = unstarted(500, {})
        login._stage = "Password"
        with pytest.raises(JlrLoginError, match="Password"):
            await login._async_authenticate({})

    async def test_a_network_failure_is_reported_as_unreachable(self) -> None:
        class Broken:
            def post(self, *args: object, **kwargs: object):
                raise aiohttp.ClientError("connection reset")

        login = JlrLogin.__new__(JlrLogin)
        login._stage = "start"
        login._session = Broken()
        with pytest.raises(JlrLoginError, match="could not reach"):
            await login._async_authenticate({})


class Recorded:
    """A response that also remembers what it was asked for."""

    def __init__(
        self,
        status: int = 200,
        payload: Any = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status, self._payload = status, payload
        self.headers = headers or {}

    async def __aenter__(self) -> Recorded:
        return self

    async def __aexit__(self, *args: object) -> bool:
        return False

    async def json(self, **kwargs: Any) -> Any:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class Calls:
    def __init__(self, *replies: Any) -> None:
        self._replies = list(replies)
        self.params: list[dict] = []
        self.bodies: list[str] = []

    def _next(self) -> Any:
        reply = self._replies.pop(0) if self._replies else Recorded()
        if isinstance(reply, Exception):
            raise reply
        return reply

    def get(self, url: str, **kwargs: Any) -> Any:
        self.params.append(kwargs.get("params") or {})
        return self._next()

    def post(self, url: str, **kwargs: Any) -> Any:
        self.bodies.append(str(kwargs.get("data") or ""))
        return self._next()


def with_calls(calls: Calls) -> JlrLogin:
    made = JlrLogin.__new__(JlrLogin)
    made._stage = "start"
    made._session = calls
    made._state, made._nonce = "a-state", "a-nonce"
    made._verifier, made._challenge = "a-verifier", "a-challenge"
    return made


class TestSeedingTheJourney:
    async def test_it_primes_the_cookie_jar(self) -> None:
        # /authorize first pins server affinity; without it the later
        # /authorize bounces back to the login UI intermittently.
        calls = Calls(Recorded(302))
        await with_calls(calls)._async_seed_authorize()
        assert calls.params[0]["code_challenge_method"] == "S256"
        assert calls.params[0]["code_challenge"] == "a-challenge"

    async def test_an_unreachable_host_is_reported(self) -> None:
        with pytest.raises(JlrLoginError, match="could not reach"):
            await with_calls(
                Calls(aiohttp.ClientError("connection reset"))
            )._async_seed_authorize()


class TestTradingTheSessionForACode:
    async def test_the_code_is_read_out_of_the_redirect(self) -> None:
        # The redirect targets the app's custom scheme, which is parsed rather
        # than followed.
        calls = Calls(
            Recorded(302, headers={"Location": "jlr://callback?code=an-auth-code"})
        )
        login = with_calls(calls)
        assert await login._async_authorize("an-am-session") == "an-auth-code"
        assert calls.params[0]["csrf"] == "an-am-session"
        assert calls.params[0]["decision"] == "allow"

    @pytest.mark.parametrize(
        "location", ["", "jlr://callback", "jlr://callback?error=denied"]
    )
    async def test_no_code_in_the_redirect_is_an_error(self, location: str) -> None:
        calls = Calls(Recorded(302, headers={"Location": location}))
        with pytest.raises(JlrLoginError, match="did not issue an authorization"):
            await with_calls(calls)._async_authorize("an-am-session")

    async def test_an_unreachable_host_is_reported(self) -> None:
        with pytest.raises(JlrLoginError, match="could not reach"):
            await with_calls(
                Calls(aiohttp.ClientError("connection reset"))
            )._async_authorize("an-am-session")


class TestSwappingTheCodeForTokens:
    async def test_the_verifier_proves_we_started_the_journey(self) -> None:
        # PKCE: without it anyone intercepting the code could redeem it.
        calls = Calls(Recorded(200, {"access_token": "a", "refresh_token": "b"}))
        login = with_calls(calls)
        assert await login._async_exchange("an-auth-code") == {
            "access_token": "a",
            "refresh_token": "b",
        }
        assert "code_verifier=a-verifier" in calls.bodies[0]
        assert "grant_type=authorization_code" in calls.bodies[0]

    async def test_a_refusal_carries_what_jlr_said(self) -> None:
        calls = Calls(
            Recorded(
                400,
                {"error": "invalid_grant", "error_description": "code already used"},
            )
        )
        with pytest.raises(JlrLoginError, match="code already used"):
            await with_calls(calls)._async_exchange("an-auth-code")

    async def test_a_refusal_with_no_detail_still_names_the_status(self) -> None:
        with pytest.raises(JlrLoginError, match="503"):
            await with_calls(Calls(Recorded(503, None)))._async_exchange("a-code")

    async def test_a_body_that_is_not_a_token_set_is_refused(self) -> None:
        with pytest.raises(JlrLoginError):
            await with_calls(Calls(Recorded(200, "not a mapping")))._async_exchange(
                "a-code"
            )

    async def test_an_unreachable_host_is_reported(self) -> None:
        with pytest.raises(JlrLoginError, match="could not reach"):
            await with_calls(
                Calls(aiohttp.ClientError("connection reset"))
            )._async_exchange("a-code")


# ------------------------------------------------------------------ passkeys
CHALLENGE = base64.b64encode(bytes(range(32))).decode()
REGISTRATION_META = {
    "_type": "WebAuthn",
    "challenge": CHALLENGE,
    "relyingPartyId": "identity.jaguarlandrover.com",
    "userId": "a-user-handle",
    "pubKeyCredParams": [{"type": "public-key", "alg": -7}],
}
SIGN_IN_META = {
    "_type": "WebAuthn",
    "_action": "webauthn_authentication",
    "challenge": CHALLENGE,
    "_relyingPartyId": "identity.jaguarlandrover.com",
    "_allowCredentials": [],
}
PASSKEY = create_credential(REGISTRATION_META)[1]


def webauthn_step(meta: dict, stage: str = "customer-webauthnLogin-passwordless"):
    """A passkey prompt, as JLR's journey presents one."""
    return {
        "stage": stage,
        "callbacks": [
            {"type": "MetadataCallback", "output": [{"name": "data", "value": meta}]},
            callback("HiddenValueCallback", "webAuthnOutcome"),
        ],
    }


def outcome(step: dict) -> str:
    return next(
        c["input"][0]["value"]
        for c in step["callbacks"]
        if c["type"] == "HiddenValueCallback"
    )


@pytest.fixture
async def with_passkey(hass):
    client = JlrLogin(hass, "someone@example.com", passkey=dict(PASSKEY))
    try:
        yield client
    finally:
        await client.async_close()


def journey(login: JlrLogin, steps: list) -> list[tuple[str, dict]]:
    """Script the network. Returns what was posted, and where."""
    posted: list[tuple[str, dict]] = []

    async def seed() -> None:
        return None

    async def authenticate(payload: dict, url: str = AUTHENTICATE_URL) -> dict:
        posted.append((url, payload))
        step = steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    async def authorize(token_id: str) -> str:
        return f"code-for-{token_id}"

    async def exchange(code: str) -> dict:
        return {"access_token": "a", "refresh_token": "b", "code": code}

    login._async_seed_authorize = seed
    login._async_authenticate = authenticate
    login._async_authorize = authorize
    login._async_exchange = exchange
    return posted


class TestTheFirstPromptWithAPasskey:
    """_fill, when Home Assistant has a passkey of its own."""

    def test_the_prompt_is_answered_with_an_assertion(self, with_passkey) -> None:
        step = webauthn_step(SIGN_IN_META)
        with_passkey._fill(step, PASSWORD)
        assert outcome(step).split("::")[3] == PASSKEY["credential_id"]

    def test_a_registration_prompt_in_the_sign_in_is_still_declined(
        self, with_passkey
    ) -> None:
        step = webauthn_step(REGISTRATION_META)
        with_passkey._fill(step, PASSWORD)
        assert outcome(step) == "unsupported"

    def test_without_a_passkey_the_password_journey_is_unchanged(self, login) -> None:
        step = webauthn_step(SIGN_IN_META)
        login._fill(step, PASSWORD)
        assert outcome(step) == "unsupported"


class TestSigningInWithThePasskey:
    """async_sign_in_with_passkey: no password, no emailed code."""

    async def test_the_journey_ends_in_tokens(self, with_passkey) -> None:
        posted = journey(
            with_passkey,
            [
                {"stage": "idp", "callbacks": [callback("SelectIdPCallback")]},
                {"stage": "landing", "callbacks": [callback("ChoiceCallback")]},
                {
                    "stage": "login-username",
                    "callbacks": [callback("ValidatedCreateUsernameCallback")],
                },
                webauthn_step(SIGN_IN_META),
                {"tokenId": "an-am-session"},
            ],
        )
        tokens = await with_passkey.async_sign_in_with_passkey()
        assert tokens["code"] == "code-for-an-am-session"
        # Kept because it is also the SSOSession cookie, which the owner
        # portal needs.
        assert with_passkey._token_id == "an-am-session"
        assert with_passkey.session_cookies()[SESSION_COOKIE] == "an-am-session"
        assert outcome(posted[-1][1]).startswith('{"type":"webauthn.get"')

    async def test_falling_through_to_the_password_is_a_rejection(
        self, with_passkey
    ) -> None:
        # Filling it in is exactly what this path exists to avoid.
        journey(
            with_passkey,
            [
                webauthn_step(SIGN_IN_META),
                {
                    "stage": "login-password",
                    "callbacks": [callback("PasswordCallback")],
                },
            ],
        )
        with pytest.raises(JlrPasskeyRejected, match="password"):
            await with_passkey.async_sign_in_with_passkey()

    async def test_being_asked_for_it_twice_is_a_rejection(self, with_passkey) -> None:
        journey(with_passkey, [webauthn_step(SIGN_IN_META)] * 2)
        with pytest.raises(JlrPasskeyRejected, match="again"):
            await with_passkey.async_sign_in_with_passkey()

    async def test_a_refusal_after_the_assertion_is_a_rejection(
        self, with_passkey
    ) -> None:
        journey(
            with_passkey,
            [webauthn_step(SIGN_IN_META), JlrSignInRefused("Authentication Failed")],
        )
        with pytest.raises(JlrPasskeyRejected):
            await with_passkey.async_sign_in_with_passkey()

    async def test_a_refusal_before_it_was_even_sent_says_nothing_about_it(
        self, with_passkey
    ) -> None:
        journey(with_passkey, [JlrSignInRefused("Authentication Failed")])
        with pytest.raises(JlrSignInRefused) as raised:
            await with_passkey.async_sign_in_with_passkey()
        assert not isinstance(raised.value, JlrPasskeyRejected)

    async def test_an_unlisted_credential_is_a_rejection(self, with_passkey) -> None:
        meta = {**SIGN_IN_META, "_allowCredentials": [{"id": [1, 2, 3]}]}
        journey(with_passkey, [webauthn_step(meta)])
        with pytest.raises(JlrPasskeyRejected, match="no longer lists"):
            await with_passkey.async_sign_in_with_passkey()

    async def test_an_unreachable_host_is_not_a_rejection(self, with_passkey) -> None:
        # Transient: the passkey may be fine, and must not be given up on.
        journey(with_passkey, [JlrLoginError("could not reach JLR sign-in")])
        with pytest.raises(JlrLoginError) as raised:
            await with_passkey.async_sign_in_with_passkey()
        assert not isinstance(raised.value, JlrPasskeyRejected)

    async def test_it_needs_a_passkey(self, login) -> None:
        with pytest.raises(JlrLoginError, match="no passkey"):
            await login.async_sign_in_with_passkey()

    async def test_a_journey_that_never_finishes_is_reported(
        self, with_passkey
    ) -> None:
        journey(
            with_passkey,
            [{"stage": "landing", "callbacks": [callback("ChoiceCallback")]}] * 50,
        )
        with pytest.raises(JlrLoginError, match="did not finish"):
            await with_passkey.async_sign_in_with_passkey()


class TestRegisteringThePasskey:
    """async_register_passkey, on the session a completed sign-in left."""

    async def test_it_needs_a_completed_sign_in(self, login) -> None:
        with pytest.raises(JlrLoginError, match="sign in before"):
            await login.async_register_passkey()

    async def test_the_new_passkey_is_registered_and_returned(self, login) -> None:
        login._token_id = "an-am-session"
        posted = journey(
            login,
            [
                webauthn_step(REGISTRATION_META, "customer-webauthnReg-usernameless"),
                {"successUrl": "https://example.invalid/done"},
            ],
        )
        record = await login.async_register_passkey()
        # JLR's own registration journey, not the sign-in one.
        assert {url for url, _ in posted} == {REGISTER_PASSKEY_URL}
        sent = outcome(posted[-1][1]).split("::")
        assert sent[0].startswith('{"type":"webauthn.create"')
        assert sent[2] == record["credential_id"]
        assert b64url(b64url_decode(record["credential_id"])) == sent[2]
        assert record["user_handle"] == "a-user-handle"

    async def test_the_session_cookie_is_presented(self, login) -> None:
        # It is the journey's only proof of who is adding the passkey.
        login._token_id = "an-am-session"
        journey(
            login,
            [
                webauthn_step(REGISTRATION_META),
                {"tokenId": "an-upgraded-session"},
            ],
        )
        await login.async_register_passkey()
        jar = {c.key: c.value for c in login._session.cookie_jar}
        assert jar[SESSION_COOKIE] == "an-am-session"
        # A session the journey upgraded is the one kept from here on.
        assert login._token_id == "an-upgraded-session"

    async def test_routine_prompts_on_the_way_are_answered(self, login) -> None:
        login._token_id = "an-am-session"
        posted = journey(
            login,
            [
                {
                    "stage": "name",
                    "callbacks": [
                        callback("ChoiceCallback", value=3),
                        callback("TextInputCallback"),
                        callback("TextOutputCallback", value="hello"),
                    ],
                },
                webauthn_step(REGISTRATION_META),
                {"successUrl": "https://example.invalid/done"},
            ],
        )
        await login.async_register_passkey()
        # The label is what the owner sees next to it in JLR's settings.
        assert answered(posted[1][1]) == [0, "Home Assistant", "hello"]

    async def test_finishing_without_asking_for_one_is_an_error(self, login) -> None:
        login._token_id = "an-am-session"
        journey(login, [{"successUrl": "https://example.invalid/done"}])
        with pytest.raises(JlrLoginError, match="without asking"):
            await login.async_register_passkey()

    async def test_being_asked_for_an_existing_passkey_is_an_error(self, login) -> None:
        login._token_id = "an-am-session"
        journey(login, [webauthn_step(SIGN_IN_META)])
        with pytest.raises(JlrLoginError, match="other than a new passkey"):
            await login.async_register_passkey()

    async def test_being_asked_twice_is_an_error(self, login) -> None:
        login._token_id = "an-am-session"
        journey(login, [webauthn_step(REGISTRATION_META)] * 2)
        with pytest.raises(JlrLoginError, match="other than a new passkey"):
            await login.async_register_passkey()

    async def test_a_journey_that_never_finishes_is_reported(self, login) -> None:
        login._token_id = "an-am-session"
        journey(
            login,
            [{"stage": "landing", "callbacks": [callback("ChoiceCallback")]}] * 50,
        )
        with pytest.raises(JlrLoginError, match="did not finish"):
            await login.async_register_passkey()
