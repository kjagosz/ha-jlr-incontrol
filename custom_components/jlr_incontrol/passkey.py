"""A software passkey, so Home Assistant can sign itself back in.

The emailed code is the expensive part of every sign-in: it needs a person,
an inbox and the next few minutes. JLR's journey offers a passkey before it
asks for a password, and answering that prompt with a valid assertion returns
a session straight away — no password, no code. So Home Assistant holds a
passkey of its own, registered once during an interactive sign-in, and uses it
whenever the refresh token or the portal's identity session dies.

This is the authenticator half: key generation, the attestation JLR stores at
registration, and the assertion that proves possession at sign-in. It talks to
nobody. The journeys that carry these strings are in auth.py.

The strings are shaped exactly as JLR's own ForgeRock JavaScript SDK builds
them, because that is what the server parses: plain strings joined by ``::``,
with binary fields written the way ``new Int8Array(buf).toString()`` writes
them. The format was taken from that SDK and proven against the live service
(registration, then a fresh sign-in with nothing but the passkey).
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import secrets
import struct
from typing import Any, TypedDict
from urllib.parse import urlparse

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from .const import IDENTITY_HOST

# The relying party and origin are JLR's identity host. The origin goes into
# clientDataJSON and is checked by the server, so it is not something to read
# from the journey: a value the server sends back is not a value it will accept.
ORIGIN = IDENTITY_HOST
DEFAULT_RP_ID = urlparse(IDENTITY_HOST).hostname or "identity.jaguarlandrover.com"

# authenticatorData flags. UP and UV say a user was present and verified —
# Home Assistant stands in for the user here, which is the whole arrangement —
# and AT says attested credential data follows, at registration only.
_FLAG_UP = 0x01
_FLAG_UV = 0x04
_FLAG_AT = 0x40

# COSE: EC2 key type, ES256, curve P-256. ES256 is the one algorithm every
# relying party accepts, and JLR's registration offers it (-7).
_COSE_ES256 = -7

# A hostname inside whatever ForgeRock put in the relying-party field. Older AM
# releases send it as a JavaScript fragment (``id: "example.com",``) rather
# than a bare value, so it is searched for rather than taken as given.
_HOSTNAME_RE = re.compile(r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")


class PasskeyRecord(TypedDict):
    """What is stored with the config entry. The private key is a credential."""

    credential_id: str
    user_handle: str | None
    rp_id: str
    private_key_pem: str


class PasskeyNotAllowed(Exception):
    """The journey named the credentials it will accept, and ours is not one."""


# ---------------------------------------------------------------- encoding
def b64url(raw: bytes) -> str:
    """Unpadded base64url, as WebAuthn writes every binary field."""
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def b64url_decode(text: str) -> bytes:
    """The inverse of ``b64url``, tolerating missing padding."""
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def int8_list(raw: bytes) -> str:
    """What ``new Int8Array(buf).toString()`` gives in the browser.

    Signed, comma-separated, no brackets. The server parses exactly this, so a
    Python list repr or unsigned bytes would be read as a different value.
    """
    return ",".join(str(b - 256 if b > 127 else b) for b in raw)


def _cbor_head(major: int, length: int) -> bytes:
    if length < 24:
        return bytes([major << 5 | length])
    if length < 0x100:
        return bytes([major << 5 | 24, length])
    if length < 0x10000:
        return bytes([major << 5 | 25]) + struct.pack(">H", length)
    return bytes([major << 5 | 26]) + struct.pack(">I", length)


def cbor(value: Any) -> bytes:
    """Just enough CBOR for an attestation object and a COSE key.

    Hand-rolled rather than a new requirement: the two structures written here
    use integers, byte and text strings and maps, nothing else.
    """
    if isinstance(value, bool):
        # bool is an int in Python; encoding True as 1 would be silently wrong.
        raise TypeError("CBOR booleans are not needed here")
    if isinstance(value, int):
        return _cbor_head(0, value) if value >= 0 else _cbor_head(1, -1 - value)
    if isinstance(value, bytes):
        return _cbor_head(2, len(value)) + value
    if isinstance(value, str):
        raw = value.encode()
        return _cbor_head(3, len(raw)) + raw
    if isinstance(value, dict):
        return _cbor_head(5, len(value)) + b"".join(
            cbor(key) + cbor(item) for key, item in value.items()
        )
    raise TypeError(f"cannot encode {type(value).__name__} as CBOR")


# ---------------------------------------------------------------- metadata
def webauthn_metadata(step: dict[str, Any]) -> dict[str, Any] | None:
    """The WebAuthn parameters a journey step carries, if it carries any."""
    for callback in step.get("callbacks", []):
        if callback.get("type") != "MetadataCallback":
            continue
        for output in callback.get("output", []):
            value = output.get("value")
            if isinstance(value, dict) and value.get("_type") == "WebAuthn":
                return value
    return None


def _meta(meta: dict[str, Any], key: str) -> Any:
    # ForgeRock has spelled these both ways across releases — the sign-in step
    # JLR serve uses "_relyingPartyId", the registration step "relyingPartyId".
    return meta.get(key, meta.get(f"_{key}"))


def is_registration(meta: dict[str, Any]) -> bool:
    """Whether the step wants a new credential rather than an existing one."""
    return "pubKeyCredParams" in meta or "registration" in str(meta.get("_action", ""))


def rp_id_from(meta: dict[str, Any]) -> str:
    """The relying party the step names, or JLR's identity host."""
    found = _HOSTNAME_RE.search(str(_meta(meta, "relyingPartyId") or ""))
    return found.group(0) if found else DEFAULT_RP_ID


def _client_data(kind: str, challenge: str) -> bytes:
    # The challenge arrives as standard base64 and is echoed back base64url:
    # the browser decodes it to bytes and the spec re-encodes the bytes.
    raw = base64.b64decode(challenge)
    return json.dumps(
        {
            "type": kind,
            "challenge": b64url(raw),
            "origin": ORIGIN,
            "crossOrigin": False,
        },
        separators=(",", ":"),
    ).encode()


def _allowed_ids(meta: dict[str, Any]) -> list[bytes]:
    """The credential ids the step will accept, where it says so legibly.

    An id we cannot read is skipped rather than counted against us: refusing
    to try over a format we failed to parse would cost the user an emailed
    code that the server might never have asked for.
    """
    allowed = _meta(meta, "allowCredentials")
    if not isinstance(allowed, list):
        return []
    ids: list[bytes] = []
    for entry in allowed:
        ident = entry.get("id") if isinstance(entry, dict) else None
        if isinstance(ident, list) and all(isinstance(b, int) for b in ident):
            ids.append(bytes(b & 0xFF for b in ident))
        elif isinstance(ident, str):
            try:
                ids.append(b64url_decode(ident))
            except ValueError:
                continue
    return ids


# ---------------------------------------------------------------- authenticator
def create_credential(meta: dict[str, Any]) -> tuple[str, PasskeyRecord]:
    """Make a new P-256 passkey; return the registration outcome and the record.

    Attestation "none": JLR ask for none, and a software key has nothing to
    attest with anyway. The AAGUID is all zeroes for the same reason.
    """
    rp_id = rp_id_from(meta)
    key = ec.generate_private_key(ec.SECP256R1())
    numbers = key.public_key().public_numbers()
    cose_key = cbor(
        {
            1: 2,
            3: _COSE_ES256,
            -1: 1,
            -2: numbers.x.to_bytes(32, "big"),
            -3: numbers.y.to_bytes(32, "big"),
        }
    )
    credential_id = secrets.token_bytes(32)
    auth_data = (
        hashlib.sha256(rp_id.encode()).digest()
        + bytes([_FLAG_UP | _FLAG_UV | _FLAG_AT])
        + struct.pack(">I", 0)
        + bytes(16)
        + struct.pack(">H", len(credential_id))
        + credential_id
        + cose_key
    )
    attestation = cbor({"fmt": "none", "attStmt": {}, "authData": auth_data})
    client_data = _client_data("webauthn.create", str(meta["challenge"]))
    outcome = (
        f"{client_data.decode()}::{int8_list(attestation)}::{b64url(credential_id)}"
    )
    user_handle = _meta(meta, "userId")
    record = PasskeyRecord(
        credential_id=b64url(credential_id),
        user_handle=str(user_handle) if user_handle else None,
        rp_id=rp_id,
        private_key_pem=key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ).decode(),
    )
    return outcome, record


def get_assertion(meta: dict[str, Any], record: PasskeyRecord) -> str:
    """Sign the step's challenge; return the authentication outcome string.

    The signature counter stays at zero. A relying party only enforces the
    counter once it has seen a non-zero one, and a software key has no secure
    place to keep one that would survive a restored backup.

    Raises PasskeyNotAllowed if the step lists the credentials it accepts and
    ours is not among them — sending it anyway could only fail.
    """
    allowed = _allowed_ids(meta)
    if allowed and b64url_decode(record["credential_id"]) not in allowed:
        raise PasskeyNotAllowed(
            "JLR no longer lists this Home Assistant passkey for the account"
        )
    key = serialization.load_pem_private_key(record["private_key_pem"].encode(), None)
    if not isinstance(key, ec.EllipticCurvePrivateKey):
        raise PasskeyNotAllowed("the stored passkey is not a P-256 key")
    auth_data = (
        hashlib.sha256(record["rp_id"].encode()).digest()
        + bytes([_FLAG_UP | _FLAG_UV])
        + struct.pack(">I", 0)
    )
    client_data = _client_data("webauthn.get", str(meta["challenge"]))
    signature = key.sign(
        auth_data + hashlib.sha256(client_data).digest(), ec.ECDSA(hashes.SHA256())
    )
    outcome = (
        f"{client_data.decode()}::{int8_list(auth_data)}::{int8_list(signature)}"
        f"::{record['credential_id']}"
    )
    # The user handle is what makes a usernameless sign-in resolve to an
    # account. JLR's SDK appends it only when the authenticator returned one.
    if record.get("user_handle"):
        outcome += f"::{record['user_handle']}"
    return outcome


def record_from(stored: Any) -> PasskeyRecord | None:
    """A stored passkey, or None if what is stored is not a usable one.

    Defensive because it comes from the config entry, which a person can edit
    and an older or newer version can have written.
    """
    if not isinstance(stored, dict):
        return None
    if not all(
        isinstance(stored.get(key), str) and stored.get(key)
        for key in ("credential_id", "rp_id", "private_key_pem")
    ):
        return None
    return PasskeyRecord(
        credential_id=stored["credential_id"],
        user_handle=stored.get("user_handle") or None,
        rp_id=stored["rp_id"],
        private_key_pem=stored["private_key_pem"],
    )
