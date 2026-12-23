"""Home Assistant's software passkey: the bytes JLR's server will parse.

Nothing here is checked against JLR at test time, so the checks that matter
are the ones a real relying party makes: the attestation decodes to the key we
hold, the assertion verifies against it, and every field is spelled the way
JLR's own ForgeRock SDK spells it. A passkey that is subtly wrong fails only at
the moment the integration needs it most — when the refresh token has died.
"""

from __future__ import annotations

import base64
import hashlib
import json
import struct
from typing import Any

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519
from jlr.passkey import (
    DEFAULT_RP_ID,
    ORIGIN,
    PasskeyNotAllowed,
    b64url,
    b64url_decode,
    cbor,
    create_credential,
    get_assertion,
    int8_list,
    is_registration,
    record_from,
    rp_id_from,
    webauthn_metadata,
)

CHALLENGE = base64.b64encode(b"\xfb\xff" + bytes(range(30))).decode()
REGISTRATION = {
    "_type": "WebAuthn",
    "challenge": CHALLENGE,
    "relyingPartyId": 'id: "identity.jaguarlandrover.com",',
    "userId": "a-user-handle",
    "userName": "someone@example.com",
    "pubKeyCredParams": [{"type": "public-key", "alg": -7}],
    "attestationPreference": "none",
}
SIGN_IN = {
    "_type": "WebAuthn",
    "_action": "webauthn_authentication",
    "challenge": CHALLENGE,
    "_relyingPartyId": "identity.jaguarlandrover.com",
    "_allowCredentials": [],
    "userVerification": "preferred",
}


# ------------------------------------------------- an independent CBOR reader
def decode(raw: bytes) -> Any:
    """Read back what cbor() wrote, without trusting cbor() to do it."""

    def item(pos: int) -> tuple[Any, int]:
        major, info = raw[pos] >> 5, raw[pos] & 0x1F
        pos += 1
        if info < 24:
            length = info
        else:
            size = {24: 1, 25: 2, 26: 4}[info]
            length = int.from_bytes(raw[pos : pos + size], "big")
            pos += size
        if major == 0:
            return length, pos
        if major == 1:
            return -1 - length, pos
        if major == 2:
            return raw[pos : pos + length], pos + length
        if major == 3:
            return raw[pos : pos + length].decode(), pos + length
        assert major == 5
        made = {}
        for _ in range(length):
            key, pos = item(pos)
            made[key], pos = item(pos)
        return made, pos

    value, end = item(0)
    assert end == len(raw), "trailing bytes"
    return value


def int8_bytes(text: str) -> bytes:
    return bytes(int(part) & 0xFF for part in text.split(","))


def public_key(record: dict) -> ec.EllipticCurvePublicKey:
    key = serialization.load_pem_private_key(record["private_key_pem"].encode(), None)
    assert isinstance(key, ec.EllipticCurvePrivateKey)
    return key.public_key()


class TestEncoding:
    def test_base64url_round_trips_without_padding(self) -> None:
        raw = b"\xfb\xff\x00"
        assert "=" not in b64url(raw)
        assert b64url_decode(b64url(raw)) == raw

    def test_bytes_are_written_as_the_browser_writes_an_int8_array(self) -> None:
        # Signed: 0x80 is -128 and 0xff is -1. Unsigned values would be read
        # as different bytes entirely.
        assert int8_list(b"\x00\x7f\x80\xff") == "0,127,-128,-1"

    @pytest.mark.parametrize(
        "value",
        [0, 23, 24, 255, 256, 65535, 65536, -1, -7, -25, b"", b"x" * 24, "fmt"],
    )
    def test_cbor_reads_back(self, value: Any) -> None:
        assert decode(cbor(value)) == value

    def test_long_byte_strings_get_the_wider_headers(self) -> None:
        assert decode(cbor(b"x" * 300)) == b"x" * 300
        assert decode(cbor(b"x" * 70000)) == b"x" * 70000

    def test_cbor_maps_keep_their_keys_and_order(self) -> None:
        assert list(decode(cbor({1: 2, 3: -7, -1: b"k"}))) == [1, 3, -1]

    @pytest.mark.parametrize("value", [True, 1.5, None])
    def test_anything_else_is_refused_rather_than_guessed(self, value: Any) -> None:
        # True is an int to Python; writing it as 1 would be silently wrong.
        with pytest.raises(TypeError):
            cbor(value)


class TestReadingTheStep:
    def test_the_webauthn_parameters_are_found(self) -> None:
        step = {
            "callbacks": [
                {"type": "HiddenValueCallback", "output": [{"value": "x"}]},
                {"type": "MetadataCallback", "output": [{"value": SIGN_IN}]},
            ]
        }
        assert webauthn_metadata(step) == SIGN_IN

    def test_other_metadata_is_not_mistaken_for_it(self) -> None:
        step = {
            "callbacks": [
                {"type": "MetadataCallback", "output": [{"value": {"_type": "X"}}]},
                {"type": "MetadataCallback", "output": [{"value": "a string"}]},
            ]
        }
        assert webauthn_metadata(step) is None

    def test_registration_is_told_apart_from_sign_in(self) -> None:
        assert is_registration(REGISTRATION)
        assert is_registration({"_action": "webauthn_registration"})
        assert not is_registration(SIGN_IN)

    def test_the_relying_party_is_read_whichever_way_it_is_spelled(self) -> None:
        # The registration step sends a JavaScript fragment; sign-in a value.
        assert rp_id_from(REGISTRATION) == "identity.jaguarlandrover.com"
        assert rp_id_from({"_relyingPartyId": "example.org"}) == "example.org"

    def test_with_no_relying_party_named_it_is_jlrs_identity_host(self) -> None:
        assert rp_id_from({}) == DEFAULT_RP_ID == "identity.jaguarlandrover.com"


class TestRegistering:
    def test_the_outcome_has_the_three_fields_jlr_parse(self) -> None:
        outcome, record = create_credential(REGISTRATION)
        client_data, attestation, credential_id = outcome.split("::")
        assert credential_id == record["credential_id"]
        assert int8_bytes(attestation)

    def test_the_client_data_echoes_the_challenge_from_our_origin(self) -> None:
        outcome, _ = create_credential(REGISTRATION)
        client_data = json.loads(outcome.split("::")[0])
        assert client_data == {
            "type": "webauthn.create",
            # Arrives as standard base64, goes back base64url — the "+" and
            # "/" in this challenge are exactly where the two differ.
            "challenge": b64url(base64.b64decode(CHALLENGE)),
            "origin": ORIGIN,
            "crossOrigin": False,
        }

    def test_the_attestation_carries_the_key_we_keep(self) -> None:
        outcome, record = create_credential(REGISTRATION)
        attestation = decode(int8_bytes(outcome.split("::")[1]))
        assert attestation["fmt"] == "none"
        assert attestation["attStmt"] == {}
        auth = attestation["authData"]
        assert auth[:32] == hashlib.sha256(b"identity.jaguarlandrover.com").digest()
        assert auth[32] == 0x45, "user present, verified, attested data"
        assert struct.unpack(">I", auth[33:37]) == (0,)
        assert auth[37:53] == bytes(16)
        length = struct.unpack(">H", auth[53:55])[0]
        assert auth[55 : 55 + length] == b64url_decode(record["credential_id"])
        cose = decode(auth[55 + length :])
        numbers = public_key(record).public_numbers()
        assert cose == {
            1: 2,
            3: -7,
            -1: 1,
            -2: numbers.x.to_bytes(32, "big"),
            -3: numbers.y.to_bytes(32, "big"),
        }

    def test_the_record_remembers_who_and_where(self) -> None:
        _, record = create_credential(REGISTRATION)
        assert record["user_handle"] == "a-user-handle"
        assert record["rp_id"] == "identity.jaguarlandrover.com"

    def test_each_registration_is_a_new_key(self) -> None:
        assert (
            create_credential(REGISTRATION)[1]["private_key_pem"]
            != create_credential(REGISTRATION)[1]["private_key_pem"]
        )

    def test_a_step_with_no_user_id_stores_no_handle(self) -> None:
        meta = {key: v for key, v in REGISTRATION.items() if key != "userId"}
        assert create_credential(meta)[1]["user_handle"] is None


class TestSigningIn:
    @pytest.fixture
    def record(self) -> dict:
        return create_credential(REGISTRATION)[1]

    def test_the_signature_verifies_against_the_registered_key(
        self, record: dict
    ) -> None:
        outcome = get_assertion(SIGN_IN, record)
        client_data, auth_data, signature, credential_id, handle = outcome.split("::")
        auth = int8_bytes(auth_data)
        assert auth == hashlib.sha256(b"identity.jaguarlandrover.com").digest() + (
            b"\x05\x00\x00\x00\x00"
        )
        public_key(record).verify(
            int8_bytes(signature),
            auth + hashlib.sha256(client_data.encode()).digest(),
            ec.ECDSA(hashes.SHA256()),
        )
        assert json.loads(client_data)["type"] == "webauthn.get"
        assert credential_id == record["credential_id"]
        assert handle == "a-user-handle"

    def test_a_tampered_challenge_would_not_verify(self, record: dict) -> None:
        # The check above is only worth something if it can fail.
        outcome = get_assertion(SIGN_IN, record)
        _, auth_data, signature, *_ = outcome.split("::")
        other = get_assertion({**SIGN_IN, "challenge": "AAAA"}, record).split("::")[0]
        with pytest.raises(InvalidSignature):
            public_key(record).verify(
                int8_bytes(signature),
                int8_bytes(auth_data) + hashlib.sha256(other.encode()).digest(),
                ec.ECDSA(hashes.SHA256()),
            )

    def test_without_a_user_handle_the_field_is_left_off(self, record: dict) -> None:
        record["user_handle"] = None
        assert len(get_assertion(SIGN_IN, record).split("::")) == 4

    def test_a_listed_credential_is_used(self, record: dict) -> None:
        ours = b64url_decode(record["credential_id"])
        as_int8 = [b - 256 if b > 127 else b for b in ours]
        for listed in (as_int8, record["credential_id"]):
            meta = {**SIGN_IN, "_allowCredentials": [{"id": listed}]}
            assert get_assertion(meta, record)

    def test_a_list_without_ours_is_refused_before_anything_is_sent(
        self, record: dict
    ) -> None:
        meta = {**SIGN_IN, "_allowCredentials": [{"id": [1, 2, 3]}]}
        with pytest.raises(PasskeyNotAllowed):
            get_assertion(meta, record)

    @pytest.mark.parametrize(
        "allowed",
        ["a JavaScript string", [{"id": "a"}], [{"id": None}], ["not a mapping"]],
    )
    def test_a_list_we_cannot_read_does_not_stop_us_trying(
        self, record: dict, allowed: Any
    ) -> None:
        # Refusing over a format we failed to parse would cost the user an
        # emailed code JLR might never have asked for.
        assert get_assertion({**SIGN_IN, "_allowCredentials": allowed}, record)

    def test_a_stored_key_that_is_not_p256_is_refused(self, record: dict) -> None:
        record["private_key_pem"] = (
            ed25519.Ed25519PrivateKey.generate()
            .private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
            .decode()
        )
        with pytest.raises(PasskeyNotAllowed):
            get_assertion(SIGN_IN, record)


class TestWhatIsStored:
    def test_a_good_record_is_read_back(self) -> None:
        _, record = create_credential(REGISTRATION)
        assert record_from(dict(record)) == record

    def test_an_empty_handle_reads_as_none(self) -> None:
        _, record = create_credential(REGISTRATION)
        assert record_from({**record, "user_handle": ""})["user_handle"] is None

    @pytest.mark.parametrize(
        "stored",
        [None, "a string", {}, {"credential_id": "x", "rp_id": "y"}],
    )
    def test_anything_else_is_no_passkey(self, stored: Any) -> None:
        assert record_from(stored) is None
