"""Signing back in with Home Assistant's own passkey, without the user.

A dead refresh token or a dead identity session used to mean an emailed code:
somebody had to notice the prompt, open their inbox and type it in within a few
minutes. With a passkey registered at setup the integration answers JLR's
passkey prompt itself and carries on. Without one — or when JLR refuse it —
nothing changes: the user is asked, exactly as before.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest

pytest.importorskip("pytest_homeassistant_custom_component")

from doubles import Doubles, FakeClient, FakePortal  # noqa: E402
from homeassistant.config_entries import (  # noqa: E402
    SOURCE_REAUTH,
    ConfigEntryState,
)
from homeassistant.core import HomeAssistant  # noqa: E402
from pytest_homeassistant_custom_component.common import (  # noqa: E402
    MockConfigEntry,
    async_fire_time_changed,
)

from custom_components.jlr_incontrol.api import JlrAuthError  # noqa: E402
from custom_components.jlr_incontrol.auth import (  # noqa: E402
    JlrLoginError,
    JlrPasskeyRejected,
)
from custom_components.jlr_incontrol.const import (  # noqa: E402
    PASSKEY_SIGN_IN_FLOOR,
    PORTAL_KEEPALIVE_INTERVAL,
)
from custom_components.jlr_incontrol.portal import JlrPortalAuthError  # noqa: E402

COORDINATOR = "custom_components.jlr_incontrol.coordinator"
PASSKEY = {
    "credential_id": "a-credential-id",
    "user_handle": "a-user-handle",
    "rp_id": "identity.jaguarlandrover.com",
    "private_key_pem": "-----BEGIN PRIVATE KEY-----",
}
NEW_COOKIES = {"SSOSession": "a-fresh-session", "lbcookie": "01"}


class FakePasskeyLogin:
    """The passkey journey, scripted."""

    error: Exception | None = None
    made: list[FakePasskeyLogin] = []

    def __init__(self, hass: Any, username: str, passkey: Any = None) -> None:
        self.username, self.passkey = username, passkey
        self.closed = False
        FakePasskeyLogin.made.append(self)

    async def async_sign_in_with_passkey(self) -> dict[str, Any]:
        if self.error is not None:
            raise self.error
        return {"access_token": "a-new-access", "refresh_token": "a-new-refresh"}

    def session_cookies(self) -> dict[str, str]:
        return dict(NEW_COOKIES)

    async def async_close(self) -> None:
        self.closed = True


@pytest.fixture(autouse=True)
def passkey_journey(monkeypatch: pytest.MonkeyPatch) -> type[FakePasskeyLogin]:
    monkeypatch.setattr(FakePasskeyLogin, "error", None)
    monkeypatch.setattr(FakePasskeyLogin, "made", [])
    monkeypatch.setattr(f"{COORDINATOR}.JlrLogin", FakePasskeyLogin)
    return FakePasskeyLogin


@pytest.fixture
def with_passkey(hass: HomeAssistant, entry: MockConfigEntry) -> MockConfigEntry:
    hass.config_entries.async_update_entry(
        entry, data={**entry.data, "passkey": dict(PASSKEY)}
    )
    return entry


def prompts(hass: HomeAssistant, entry: MockConfigEntry) -> list[dict]:
    return list(entry.async_get_active_flows(hass, {SOURCE_REAUTH}))


async def set_up_with_a_dead_token(
    hass: HomeAssistant,
    entry: MockConfigEntry,
    doubles: Doubles,
    *,
    cured: bool = True,
) -> None:
    def build(*args: object, **kwargs: object) -> object:
        made = FakeClient(*args, **kwargs)
        made.connect_error = JlrAuthError("token refresh was refused (invalid_grant)")
        made.tokens_cure = cured
        doubles.client = made
        return made

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(f"{COORDINATOR}.JlrClient", build)
        await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()


async def keepalive(hass: HomeAssistant, freezer: Any) -> None:
    freezer.tick(PORTAL_KEEPALIVE_INTERVAL + timedelta(seconds=1))
    async_fire_time_changed(hass)
    await hass.async_block_till_done()


class TestADeadRefreshToken:
    async def test_the_passkey_signs_it_back_in_without_asking(
        self,
        hass: HomeAssistant,
        with_passkey: MockConfigEntry,
        doubles: Doubles,
        passkey_journey: type[FakePasskeyLogin],
    ) -> None:
        await set_up_with_a_dead_token(hass, with_passkey, doubles)
        assert with_passkey.state is ConfigEntryState.LOADED
        assert not prompts(hass, with_passkey)
        login = passkey_journey.made[0]
        assert login.passkey == PASSKEY
        assert login.username == "someone@example.com"
        assert login.closed

    async def test_what_it_gets_is_kept_as_a_sign_in_would_keep_it(
        self, hass: HomeAssistant, with_passkey: MockConfigEntry, doubles: Doubles
    ) -> None:
        # The new refresh token rotates like any other, and the identity
        # session is what the owner portal rides — both have to survive a
        # restart, or the next one costs an emailed code after all.
        await set_up_with_a_dead_token(hass, with_passkey, doubles)
        assert with_passkey.data["refresh_token"] == "a-new-refresh"
        assert with_passkey.data["sso_cookies"] == NEW_COOKIES
        assert doubles.portal.adopted == NEW_COOKIES

    async def test_without_a_passkey_the_user_is_asked_as_before(
        self,
        hass: HomeAssistant,
        entry: MockConfigEntry,
        doubles: Doubles,
        passkey_journey: type[FakePasskeyLogin],
    ) -> None:
        await set_up_with_a_dead_token(hass, entry, doubles)
        assert entry.state is ConfigEntryState.SETUP_ERROR
        assert prompts(hass, entry)
        assert not passkey_journey.made

    @pytest.mark.parametrize(
        "error",
        [
            JlrPasskeyRejected("JLR asked for a password instead"),
            JlrLoginError("could not reach JLR sign-in"),
            RuntimeError("something nobody predicted"),
        ],
    )
    async def test_a_passkey_that_fails_falls_back_to_asking(
        self,
        hass: HomeAssistant,
        with_passkey: MockConfigEntry,
        doubles: Doubles,
        passkey_journey: type[FakePasskeyLogin],
        error: Exception,
    ) -> None:
        passkey_journey.error = error
        await set_up_with_a_dead_token(hass, with_passkey, doubles)
        assert with_passkey.state is ConfigEntryState.SETUP_ERROR
        assert prompts(hass, with_passkey)
        assert passkey_journey.made[0].closed

    async def test_new_tokens_that_do_not_help_are_not_chased(
        self,
        hass: HomeAssistant,
        with_passkey: MockConfigEntry,
        doubles: Doubles,
        passkey_journey: type[FakePasskeyLogin],
    ) -> None:
        # One more go after signing in, not a loop of sign-ins.
        await set_up_with_a_dead_token(hass, with_passkey, doubles, cured=False)
        assert with_passkey.state is ConfigEntryState.SETUP_ERROR
        assert prompts(hass, with_passkey)
        assert len(passkey_journey.made) == 1


class TestADeadPortalSession:
    async def test_the_passkey_mends_it_without_a_prompt(
        self,
        hass: HomeAssistant,
        with_passkey: MockConfigEntry,
        loaded: Doubles,
        freezer: Any,
    ) -> None:
        loaded.portal.error = JlrPortalAuthError("the portal signed us out")
        await keepalive(hass, freezer)
        assert not prompts(hass, with_passkey)
        assert loaded.portal.adopted == NEW_COOKIES
        assert with_passkey.data["sso_cookies"] == NEW_COOKIES

    async def test_the_next_read_uses_the_new_session_straight_away(
        self,
        hass: HomeAssistant,
        with_passkey: MockConfigEntry,
        loaded: Doubles,
        freezer: Any,
    ) -> None:
        # Rather than sitting out the six-hour back-off a refusal earns.
        loaded.portal.error = JlrPortalAuthError("the portal signed us out")
        coordinator = with_passkey.runtime_data
        asked = len(loaded.portal.asked)
        await keepalive(hass, freezer)
        await coordinator.async_refresh()
        assert coordinator._portal_signed_out is None
        assert len(loaded.portal.asked) > asked

    async def test_a_refused_passkey_asks_the_user_as_before(
        self,
        hass: HomeAssistant,
        with_passkey: MockConfigEntry,
        loaded: Doubles,
        passkey_journey: type[FakePasskeyLogin],
        freezer: Any,
    ) -> None:
        passkey_journey.error = JlrPasskeyRejected("not listed any more")
        loaded.portal.error = JlrPortalAuthError("the portal signed us out")
        await keepalive(hass, freezer)
        assert prompts(hass, with_passkey)
        assert loaded.portal.adopted is None

    async def test_a_read_that_finds_it_dead_tries_the_passkey_too(
        self,
        hass: HomeAssistant,
        with_passkey: MockConfigEntry,
        doubles: Doubles,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Not only the keep-alive: the very first read can be the one to find
        # out, after a restart that took longer than the session lives.
        monkeypatch.setattr(
            FakePortal, "error", JlrPortalAuthError("the portal signed us out")
        )
        assert await hass.config_entries.async_setup(with_passkey.entry_id)
        await hass.async_block_till_done()
        assert not prompts(hass, with_passkey)
        assert doubles.portal.adopted == NEW_COOKIES


class TestNotHammeringJlr:
    async def test_a_second_failure_inside_the_floor_does_not_sign_in_again(
        self,
        hass: HomeAssistant,
        with_passkey: MockConfigEntry,
        loaded: Doubles,
        passkey_journey: type[FakePasskeyLogin],
    ) -> None:
        coordinator = with_passkey.runtime_data
        passkey_journey.error = JlrLoginError("could not reach JLR sign-in")
        assert not await coordinator._async_passkey_sign_in("first")
        passkey_journey.error = None
        assert not await coordinator._async_passkey_sign_in("second")
        assert len(passkey_journey.made) == 1

    async def test_after_the_floor_it_is_tried_again(
        self,
        hass: HomeAssistant,
        with_passkey: MockConfigEntry,
        loaded: Doubles,
        passkey_journey: type[FakePasskeyLogin],
        freezer: Any,
    ) -> None:
        # A transient failure must heal itself, not wait for a restart.
        coordinator = with_passkey.runtime_data
        passkey_journey.error = JlrLoginError("could not reach JLR sign-in")
        assert not await coordinator._async_passkey_sign_in("first")
        passkey_journey.error = None
        freezer.tick(PASSKEY_SIGN_IN_FLOOR + timedelta(seconds=1))
        assert await coordinator._async_passkey_sign_in("later")
        assert len(passkey_journey.made) == 2

    async def test_a_refused_passkey_is_never_tried_again_this_load(
        self,
        hass: HomeAssistant,
        with_passkey: MockConfigEntry,
        loaded: Doubles,
        passkey_journey: type[FakePasskeyLogin],
        freezer: Any,
    ) -> None:
        # Only an interactive sign-in can change JLR's mind, and that reloads.
        coordinator = with_passkey.runtime_data
        passkey_journey.error = JlrPasskeyRejected("not listed any more")
        assert not await coordinator._async_passkey_sign_in("first")
        passkey_journey.error = None
        freezer.tick(PASSKEY_SIGN_IN_FLOOR * 10)
        assert not await coordinator._async_passkey_sign_in("much later")
        assert len(passkey_journey.made) == 1

    async def test_one_sign_in_answers_two_reports_of_the_same_death(
        self,
        hass: HomeAssistant,
        with_passkey: MockConfigEntry,
        loaded: Doubles,
        passkey_journey: type[FakePasskeyLogin],
    ) -> None:
        # The token and the portal notice a dead session within seconds of
        # each other. The second is answered by the first's sign-in — once.
        coordinator = with_passkey.runtime_data
        assert await coordinator._async_passkey_sign_in("the token died")
        assert await coordinator._async_passkey_sign_in("the portal died")
        assert not await coordinator._async_passkey_sign_in("it died again")
        assert len(passkey_journey.made) == 1

    async def test_a_stored_passkey_that_is_not_usable_is_no_passkey(
        self,
        hass: HomeAssistant,
        entry: MockConfigEntry,
        loaded: Doubles,
        passkey_journey: type[FakePasskeyLogin],
    ) -> None:
        hass.config_entries.async_update_entry(
            entry, data={**entry.data, "passkey": {"credential_id": "half"}}
        )
        assert not await entry.runtime_data._async_passkey_sign_in("dead")
        assert not passkey_journey.made

    async def test_a_later_success_withdraws_the_prompt_an_earlier_failure_left(
        self,
        hass: HomeAssistant,
        with_passkey: MockConfigEntry,
        loaded: Doubles,
    ) -> None:
        # Left standing, it would cost somebody an emailed code to fix nothing.
        with_passkey.async_start_reauth(hass)
        await hass.async_block_till_done()
        assert prompts(hass, with_passkey)
        assert await with_passkey.runtime_data._async_passkey_sign_in("dead")
        await hass.async_block_till_done()
        assert not prompts(hass, with_passkey)
