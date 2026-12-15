//! Sign in with ChatGPT: OpenAI's preview that lets an open-source, locally
//! hosted app use the signer's ChatGPT plan (DESIGN.md § ChatGPT sign-in).
//! This module holds the OAuth client and the model list. The terminal
//! flow, the loopback listener and credential storage live in the binary.
//!
//! Checked 2026-12-15 against developers.openai.com/siwc/token-sharing-open-source
//! (sign-in, token-reference, profiles-and-sessions, errors-and-recovery,
//! models-and-inference) and auth.openai.com/.well-known/openid-configuration:
//! - Authorization: the browser opens `/api/accounts/authorize` with PKCE
//!   (`S256`), a fresh `state` and `nonce`, `resource=https://api.openai.com/v1`
//!   and the scopes `openid profile email offline_access resource.invoke
//!   chatgpt.tokens.use.direct`. A first sign-in registers a client:
//!   `client_id=dynamic_agent_client` with `agent_name_hint` and the host's
//!   `ext_agent_host_id`, and the callback returns the issued `client_id`.
//!   Every later sign-in, exchange, refresh and revocation uses that id, and
//!   reauthorization omits `agent_name_hint`.
//! - Redirect: `http://127.0.0.1:{port}/auth/callback`; only the port may
//!   vary between sign-ins, and `localhost` is not accepted.
//! - Tokens: form-encoded POSTs to `/api/accounts/oauth/token` without a
//!   client secret. Access tokens last an hour; refresh tokens last 30 days
//!   and are replaced on every refresh.
//! - ID token: RS256 with keys at `/.well-known/jwks.json`; the issuer is
//!   `https://auth.openai.com`, the audience the issued client id, and the
//!   nonce the one sent. Plan use needs `chatgpt.tokens.use.direct` among the
//!   granted scopes; a valid ID token alone does not grant it.
//! - Revocation: a form POST to `/api/accounts/oauth/revoke` with the
//!   refresh token; an empty 200 means revoked, also for a dead token.
//! - Models: `GET https://api.openai.com/v1/models` with the access token
//!   returns a `models` array; entries with `visibility: "list"` are the
//!   ones to show, in the server's order.

use std::fmt;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde::Deserialize;
use serde_json::Value;

pub const AUTH_BASE_URL: &str = "https://auth.openai.com";
pub const ISSUER: &str = "https://auth.openai.com";
pub const RESOURCE: &str = "https://api.openai.com/v1";
pub const DYNAMIC_CLIENT_ID: &str = "dynamic_agent_client";
pub const PLAN_SCOPE: &str = "chatgpt.tokens.use.direct";
pub const SCOPES: &str =
    "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct";
pub const CALLBACK_PATH: &str = "/auth/callback";
pub const USAGE_SETTINGS_URL: &str = "https://chatgpt.com/settings/usage";

const AUTHORIZE_PATH: &str = "/api/accounts/authorize";
const TOKEN_PATH: &str = "/api/accounts/oauth/token";
const REVOKE_PATH: &str = "/api/accounts/oauth/revoke";
const JWKS_PATH: &str = "/.well-known/jwks.json";
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
/// Clock difference tolerated when checking an ID token's expiry.
const CLOCK_LEEWAY_SECS: u64 = 60;

/// Refresh error codes after which the refresh token can't be used again
/// and the user has to sign in anew (errors-and-recovery, refresh errors).
const UNUSABLE_REFRESH_CODES: [&str; 6] = [
    "invalid_grant",
    "invalid_refresh_token",
    "token_expired",
    "refresh_token_expired",
    "refresh_token_invalidated",
    "refresh_token_reused",
];

#[derive(Debug)]
pub enum ChatGptError {
    /// The callback's `state` is not the one this attempt sent.
    StateMismatch,
    /// The callback carried an OAuth `error`, such as `access_denied`.
    Authorization {
        error: String,
        description: Option<String>,
    },
    /// The callback is not a usable authorization response.
    Callback(String),
    /// An HTTP error from OpenAI, with its machine-readable code when the
    /// body had one.
    Http {
        status: u16,
        code: Option<String>,
        message: Option<String>,
    },
    Transport(String),
    /// A response body that is not what the docs describe.
    Response(String),
    InvalidIdToken(String),
}

impl ChatGptError {
    /// Whether a refresh failed because the refresh token is dead, so the
    /// stored tokens should be cleared and the user asked to sign in again.
    pub fn is_unusable_refresh_token(&self) -> bool {
        matches!(self, Self::Http { code: Some(code), .. }
            if UNUSABLE_REFRESH_CODES.contains(&code.as_str()))
    }

    /// Whether the failure may pass on retry: a transport error or a 5xx.
    pub fn is_temporary(&self) -> bool {
        match self {
            Self::Transport(_) => true,
            Self::Http { status, .. } => *status >= 500,
            _ => false,
        }
    }
}

impl fmt::Display for ChatGptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StateMismatch => write!(
                f,
                "the sign-in response does not belong to this attempt (state mismatch)"
            ),
            Self::Authorization { error, description } => {
                write!(f, "sign-in failed: {error}")?;
                if let Some(description) = description {
                    write!(f, " ({description})")?;
                }
                Ok(())
            }
            Self::Callback(message) => write!(f, "sign-in response unusable: {message}"),
            Self::Http {
                status,
                code,
                message,
            } => {
                write!(f, "OpenAI returned HTTP {status}")?;
                if let Some(code) = code {
                    write!(f, " {code}")?;
                }
                if let Some(message) = message {
                    write!(f, ": {message}")?;
                }
                Ok(())
            }
            Self::Transport(message) => write!(f, "request to OpenAI failed: {message}"),
            Self::Response(message) => write!(f, "unexpected response from OpenAI: {message}"),
            Self::InvalidIdToken(message) => write!(f, "ID token rejected: {message}"),
        }
    }
}

impl std::error::Error for ChatGptError {}

/// 32 random bytes, base64url without padding: a `state`, `nonce` or PKCE
/// verifier (43 characters, inside RFC 7636's 43–128).
pub fn random_token() -> String {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).expect("secure random bytes");
    URL_SAFE_NO_PAD.encode(bytes)
}

/// A random `urn:uuid:` (version 4), the host id format the docs suggest.
pub fn new_host_id() -> String {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).expect("secure random bytes");
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let hex: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
    format!(
        "urn:uuid:{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

/// A PKCE verifier and its `S256` challenge.
pub struct Pkce {
    pub verifier: String,
    pub challenge: String,
}

impl Pkce {
    pub fn generate() -> Self {
        Self::from_verifier(random_token())
    }

    pub fn from_verifier(verifier: String) -> Self {
        let digest = aws_lc_rs::digest::digest(&aws_lc_rs::digest::SHA256, verifier.as_bytes());
        let challenge = URL_SAFE_NO_PAD.encode(digest.as_ref());
        Self {
            verifier,
            challenge,
        }
    }
}

/// What one authorization attempt sends.
pub struct AuthorizeParams<'a> {
    /// The issued client id of an earlier registration; `None` registers.
    pub client_id: Option<&'a str>,
    pub agent_name: &'a str,
    pub host_id: &'a str,
    /// The registered account's email, to preselect it.
    pub login_hint: Option<&'a str>,
    pub redirect_uri: &'a str,
    pub state: &'a str,
    pub nonce: &'a str,
    pub code_challenge: &'a str,
    /// Ask for consent again, after an earlier sign-in that didn't grant
    /// plan use (`prompt=consent`, errors-and-recovery).
    pub consent: bool,
}

/// The browser URL for an authorization attempt.
pub fn authorize_url(auth_base: &str, params: &AuthorizeParams<'_>) -> String {
    let mut url = url::Url::parse(&format!("{}{AUTHORIZE_PATH}", trim_slash(auth_base)))
        .expect("valid authorization URL");
    {
        let mut query = url.query_pairs_mut();
        match params.client_id {
            Some(client_id) => {
                query.append_pair("client_id", client_id);
            }
            None => {
                query.append_pair("client_id", DYNAMIC_CLIENT_ID);
                query.append_pair("agent_name_hint", params.agent_name);
            }
        }
        query.append_pair("ext_agent_host_id", params.host_id);
        if let Some(login_hint) = params.login_hint {
            query.append_pair("login_hint", login_hint);
        }
        query
            .append_pair("response_type", "code")
            .append_pair("redirect_uri", params.redirect_uri)
            .append_pair("scope", SCOPES)
            .append_pair("resource", RESOURCE)
            .append_pair("state", params.state)
            .append_pair("nonce", params.nonce)
            .append_pair("code_challenge_method", "S256")
            .append_pair("code_challenge", params.code_challenge);
        if params.consent {
            query.append_pair("prompt", "consent");
        }
    }
    url.into()
}

/// A successful authorization callback.
#[derive(Debug, PartialEq, Eq)]
pub struct Callback {
    pub code: String,
    /// The issued client id: present on a new registration, maybe absent on
    /// a returning sign-in.
    pub client_id: Option<String>,
}

/// Reads the callback's query string. `state` is checked before anything
/// else, an OAuth `error` included.
pub fn parse_callback(query: &str, expected_state: &str) -> Result<Callback, ChatGptError> {
    let mut state = None;
    let mut code = None;
    let mut client_id = None;
    let mut error = None;
    let mut description = None;
    for (key, value) in url::form_urlencoded::parse(query.as_bytes()) {
        let slot = match key.as_ref() {
            "state" => &mut state,
            "code" => &mut code,
            "client_id" => &mut client_id,
            "error" => &mut error,
            "error_description" => &mut description,
            _ => continue,
        };
        *slot = Some(value.into_owned());
    }
    if state.as_deref() != Some(expected_state) {
        return Err(ChatGptError::StateMismatch);
    }
    if let Some(error) = error {
        return Err(ChatGptError::Authorization { error, description });
    }
    let code = code
        .filter(|code| !code.is_empty())
        .ok_or_else(|| ChatGptError::Callback("no authorization code".to_string()))?;
    Ok(Callback {
        code,
        client_id: client_id.filter(|id| !id.is_empty()),
    })
}

/// The token endpoint's answer. Debug output leaves the tokens out.
#[derive(Deserialize)]
pub struct TokenResponse {
    pub access_token: String,
    #[serde(default)]
    pub refresh_token: Option<String>,
    #[serde(default)]
    pub id_token: Option<String>,
    #[serde(default)]
    pub expires_in: Option<u64>,
    /// Space-separated granted scopes.
    #[serde(default)]
    pub scope: Option<String>,
    /// Listed in the token reference without a type or meaning; kept when
    /// it is Unix seconds.
    #[serde(default)]
    pub earliest_refresh_at: Option<Value>,
}

impl TokenResponse {
    pub fn scopes(&self) -> Vec<String> {
        self.scope
            .as_deref()
            .unwrap_or_default()
            .split_whitespace()
            .map(str::to_string)
            .collect()
    }

    pub fn earliest_refresh_at_secs(&self) -> Option<u64> {
        self.earliest_refresh_at.as_ref().and_then(Value::as_u64)
    }
}

impl fmt::Debug for TokenResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TokenResponse")
            .field("expires_in", &self.expires_in)
            .field("scope", &self.scope)
            .finish_non_exhaustive()
    }
}

/// One entry of the account's model list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanModel {
    pub slug: String,
    pub display_name: String,
}

/// OpenAI's published ID-token keys.
#[derive(Debug, Clone, Deserialize)]
pub struct Jwks {
    pub keys: Vec<Jwk>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Jwk {
    #[serde(default)]
    pub kid: Option<String>,
    pub kty: String,
    #[serde(default)]
    pub n: Option<String>,
    #[serde(default)]
    pub e: Option<String>,
}

/// The validated identity of an ID token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdClaims {
    pub subject: String,
    pub email: Option<String>,
}

/// Checks an ID token as the sign-in guide asks: the RS256 signature
/// against `jwks`, the issuer, the audience against the issued client id,
/// the expiry and the nonce. `now` is Unix seconds.
pub fn validate_id_token(
    token: &str,
    jwks: &Jwks,
    client_id: &str,
    nonce: &str,
    now: u64,
) -> Result<IdClaims, ChatGptError> {
    let invalid = |message: &str| ChatGptError::InvalidIdToken(message.to_string());
    let mut parts = token.split('.');
    let (Some(header_segment), Some(payload_segment), Some(signature_segment), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(invalid("not a JWT"));
    };
    let header: Value =
        decode_segment(header_segment).ok_or_else(|| invalid("unreadable header"))?;
    if header.get("alg").and_then(Value::as_str) != Some("RS256") {
        return Err(invalid("not signed with RS256"));
    }
    let kid = header.get("kid").and_then(Value::as_str);
    let mut rsa_keys = jwks.keys.iter().filter(|key| key.kty == "RSA");
    let key = match kid {
        Some(kid) => rsa_keys.find(|key| key.kid.as_deref() == Some(kid)),
        None => {
            let keys: Vec<&Jwk> = rsa_keys.collect();
            (keys.len() == 1).then(|| keys[0])
        }
    }
    .ok_or_else(|| invalid("signed with a key OpenAI doesn't publish"))?;
    let modulus = key
        .n
        .as_deref()
        .and_then(decode_unsigned)
        .ok_or_else(|| invalid("published key has no usable modulus"))?;
    let exponent = key
        .e
        .as_deref()
        .and_then(decode_unsigned)
        .ok_or_else(|| invalid("published key has no usable exponent"))?;
    let signature = URL_SAFE_NO_PAD
        .decode(signature_segment)
        .map_err(|_| invalid("unreadable signature"))?;
    // The signature covers the first two segments as sent.
    let signed = &token[..header_segment.len() + 1 + payload_segment.len()];
    aws_lc_rs::signature::RsaPublicKeyComponents {
        n: modulus,
        e: exponent,
    }
    .verify(
        &aws_lc_rs::signature::RSA_PKCS1_2048_8192_SHA256,
        signed.as_bytes(),
        &signature,
    )
    .map_err(|_| invalid("signature does not verify"))?;

    let claims: Value =
        decode_segment(payload_segment).ok_or_else(|| invalid("unreadable claims"))?;
    if claims.get("iss").and_then(Value::as_str) != Some(ISSUER) {
        return Err(invalid("wrong issuer"));
    }
    let audience_matches = match claims.get("aud") {
        Some(Value::String(audience)) => audience == client_id,
        Some(Value::Array(audiences)) => audiences.iter().any(|a| a.as_str() == Some(client_id)),
        _ => false,
    };
    if !audience_matches {
        return Err(invalid("issued for another client"));
    }
    let expires = claims
        .get("exp")
        .and_then(Value::as_u64)
        .ok_or_else(|| invalid("no expiry"))?;
    if expires + CLOCK_LEEWAY_SECS <= now {
        return Err(invalid("expired"));
    }
    if claims.get("nonce").and_then(Value::as_str) != Some(nonce) {
        return Err(invalid("nonce does not match this sign-in"));
    }
    let subject = claims
        .get("sub")
        .and_then(Value::as_str)
        .filter(|sub| !sub.is_empty())
        .ok_or_else(|| invalid("no subject"))?;
    Ok(IdClaims {
        subject: subject.to_string(),
        email: claims
            .get("email")
            .and_then(Value::as_str)
            .map(str::to_string),
    })
}

fn decode_segment(segment: &str) -> Option<Value> {
    let bytes = URL_SAFE_NO_PAD.decode(segment).ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// A base64url big-endian integer without leading zero bytes, as
/// aws-lc-rs takes RSA key components.
fn decode_unsigned(value: &str) -> Option<Vec<u8>> {
    let bytes = URL_SAFE_NO_PAD.decode(value).ok()?;
    let start = bytes.iter().position(|byte| *byte != 0)?;
    Some(bytes[start..].to_vec())
}

fn trim_slash(base: &str) -> &str {
    base.trim_end_matches('/')
}

/// The OAuth and model-list client.
#[derive(Clone)]
pub struct ChatGptAuth {
    http: reqwest::Client,
    auth_base: String,
    api_base: String,
}

impl Default for ChatGptAuth {
    fn default() -> Self {
        Self::with_base_urls(AUTH_BASE_URL, RESOURCE)
    }
}

impl ChatGptAuth {
    /// Points the client at other hosts, for tests.
    pub fn with_base_urls(auth_base: &str, api_base: &str) -> Self {
        Self {
            http: reqwest::Client::builder()
                .connect_timeout(CONNECT_TIMEOUT)
                .timeout(REQUEST_TIMEOUT)
                .build()
                .expect("valid reqwest client configuration"),
            auth_base: trim_slash(auth_base).to_string(),
            api_base: trim_slash(api_base).to_string(),
        }
    }

    pub fn auth_base(&self) -> &str {
        &self.auth_base
    }

    /// Exchanges an authorization code. `redirect_uri` must be the one the
    /// authorization request sent.
    pub async fn exchange_code(
        &self,
        client_id: &str,
        code: &str,
        code_verifier: &str,
        redirect_uri: &str,
    ) -> Result<TokenResponse, ChatGptError> {
        self.token_request(&[
            ("grant_type", "authorization_code"),
            ("client_id", client_id),
            ("code", code),
            ("code_verifier", code_verifier),
            ("redirect_uri", redirect_uri),
            ("resource", RESOURCE),
        ])
        .await
    }

    /// Renews the access token. The answer holds a replacement refresh
    /// token, and the one sent stops working.
    pub async fn refresh(
        &self,
        client_id: &str,
        refresh_token: &str,
    ) -> Result<TokenResponse, ChatGptError> {
        self.token_request(&[
            ("grant_type", "refresh_token"),
            ("client_id", client_id),
            ("refresh_token", refresh_token),
            ("resource", RESOURCE),
        ])
        .await
    }

    /// Ends the renewable session at OpenAI.
    pub async fn revoke(&self, client_id: &str, refresh_token: &str) -> Result<(), ChatGptError> {
        let response = self
            .post_form(
                REVOKE_PATH,
                &[
                    ("token", refresh_token),
                    ("token_type_hint", "refresh_token"),
                    ("client_id", client_id),
                ],
            )
            .await?;
        let status = response.status();
        if status.is_success() {
            return Ok(());
        }
        Err(http_error(status.as_u16(), &read_body(response).await?))
    }

    pub async fn jwks(&self) -> Result<Jwks, ChatGptError> {
        let response = self
            .http
            .get(format!("{}{JWKS_PATH}", self.auth_base))
            .send()
            .await
            .map_err(transport_error)?;
        let status = response.status();
        let body = read_body(response).await?;
        if !status.is_success() {
            return Err(http_error(status.as_u16(), &body));
        }
        serde_json::from_slice(&body)
            .map_err(|error| ChatGptError::Response(format!("signing keys: {error}")))
    }

    /// The signed-in account's models meant for display, in the server's
    /// order.
    pub async fn list_models(&self, access_token: &str) -> Result<Vec<PlanModel>, ChatGptError> {
        let response = self
            .http
            .get(format!("{}/models", self.api_base))
            .bearer_auth(access_token)
            .send()
            .await
            .map_err(transport_error)?;
        let status = response.status();
        let body = read_body(response).await?;
        if !status.is_success() {
            return Err(http_error(status.as_u16(), &body));
        }
        let value: Value = serde_json::from_slice(&body)
            .map_err(|error| ChatGptError::Response(format!("model list: {error}")))?;
        let models = value
            .get("models")
            .and_then(Value::as_array)
            .ok_or_else(|| ChatGptError::Response("model list has no `models` array".into()))?;
        Ok(models
            .iter()
            .filter(|model| model.get("visibility").and_then(Value::as_str) == Some("list"))
            .filter_map(|model| {
                let slug = model.get("slug").and_then(Value::as_str)?;
                let display_name = model
                    .get("display_name")
                    .and_then(Value::as_str)
                    .unwrap_or(slug);
                Some(PlanModel {
                    slug: slug.to_string(),
                    display_name: display_name.to_string(),
                })
            })
            .collect())
    }

    async fn token_request(&self, form: &[(&str, &str)]) -> Result<TokenResponse, ChatGptError> {
        let response = self.post_form(TOKEN_PATH, form).await?;
        let status = response.status();
        let body = read_body(response).await?;
        if !status.is_success() {
            return Err(http_error(status.as_u16(), &body));
        }
        serde_json::from_slice(&body)
            .map_err(|error| ChatGptError::Response(format!("token response: {error}")))
    }

    async fn post_form(
        &self,
        path: &str,
        form: &[(&str, &str)],
    ) -> Result<reqwest::Response, ChatGptError> {
        let body = url::form_urlencoded::Serializer::new(String::new())
            .extend_pairs(form)
            .finish();
        self.http
            .post(format!("{}{path}", self.auth_base))
            .header(
                reqwest::header::CONTENT_TYPE,
                "application/x-www-form-urlencoded",
            )
            .body(body)
            .send()
            .await
            .map_err(transport_error)
    }
}

fn transport_error(error: reqwest::Error) -> ChatGptError {
    let mut message = error.to_string();
    let mut source = std::error::Error::source(&error);
    while let Some(cause) = source {
        message.push_str(&format!(": {cause}"));
        source = cause.source();
    }
    ChatGptError::Transport(message)
}

async fn read_body(response: reqwest::Response) -> Result<Vec<u8>, ChatGptError> {
    response
        .bytes()
        .await
        .map(|bytes| bytes.to_vec())
        .map_err(transport_error)
}

/// Reads an error body in the shapes the docs name: OAuth's
/// `{"error": "...", "error_description": "..."}`, a Responses-style
/// `{"error": {"code", "message"}}`, or admission's `{"detail": "..."}`.
fn http_error(status: u16, body: &[u8]) -> ChatGptError {
    let value: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
    let (code, message) = match value.get("error") {
        // OAuth's shape; OpenAI adds an `error_reason` beside the code.
        Some(Value::String(code)) => (
            Some(code.clone()),
            match (
                value.get("error_description").and_then(Value::as_str),
                value.get("error_reason").and_then(Value::as_str),
            ) {
                (Some(description), Some(reason)) => Some(format!("{description} ({reason})")),
                (Some(text), None) | (None, Some(text)) => Some(text.to_string()),
                (None, None) => None,
            },
        ),
        Some(error @ Value::Object(_)) => (
            error
                .get("code")
                .and_then(Value::as_str)
                .map(str::to_string),
            error
                .get("message")
                .and_then(Value::as_str)
                .map(str::to_string),
        ),
        _ => (
            None,
            value
                .get("detail")
                .and_then(Value::as_str)
                .map(str::to_string),
        ),
    };
    ChatGptError::Http {
        status,
        code,
        message,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pkce_matches_the_rfc_7636_example() {
        let pkce = Pkce::from_verifier("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk".to_string());
        assert_eq!(
            pkce.challenge,
            "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
        );
    }

    #[test]
    fn random_tokens_are_long_enough_for_pkce_and_differ() {
        let first = random_token();
        assert_eq!(first.len(), 43);
        assert_ne!(first, random_token());
    }

    #[test]
    fn host_ids_are_version_4_uuid_urns() {
        let id = new_host_id();
        let uuid = id.strip_prefix("urn:uuid:").expect("urn prefix");
        let groups: Vec<&str> = uuid.split('-').collect();
        assert_eq!(
            groups.iter().map(|g| g.len()).collect::<Vec<_>>(),
            [8, 4, 4, 4, 12]
        );
        assert!(groups[2].starts_with('4'), "{id}");
        assert!(matches!(&groups[3][..1], "8" | "9" | "a" | "b"), "{id}");
        assert_ne!(id, new_host_id());
    }

    fn query_of(url: &str) -> Vec<(String, String)> {
        url::Url::parse(url)
            .unwrap()
            .query_pairs()
            .map(|(k, v)| (k.into_owned(), v.into_owned()))
            .collect()
    }

    fn params<'a>(client_id: Option<&'a str>, login_hint: Option<&'a str>) -> AuthorizeParams<'a> {
        AuthorizeParams {
            client_id,
            agent_name: "tellm",
            host_id: "urn:uuid:host",
            login_hint,
            redirect_uri: "http://127.0.0.1:1455/auth/callback",
            state: "the-state",
            nonce: "the-nonce",
            code_challenge: "the-challenge",
            consent: false,
        }
    }

    #[test]
    fn first_sign_in_registers_a_dynamic_client() {
        let url = authorize_url("https://auth.example/", &params(None, None));
        assert!(url.starts_with("https://auth.example/api/accounts/authorize?"));
        let query = query_of(&url);
        let expected: Vec<(String, String)> = [
            ("client_id", "dynamic_agent_client"),
            ("agent_name_hint", "tellm"),
            ("ext_agent_host_id", "urn:uuid:host"),
            ("response_type", "code"),
            ("redirect_uri", "http://127.0.0.1:1455/auth/callback"),
            ("scope", SCOPES),
            ("resource", "https://api.openai.com/v1"),
            ("state", "the-state"),
            ("nonce", "the-nonce"),
            ("code_challenge_method", "S256"),
            ("code_challenge", "the-challenge"),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        assert_eq!(query, expected);
    }

    #[test]
    fn returning_sign_in_reuses_the_issued_client_without_a_name_hint() {
        let mut request = params(Some("oaiapp_123"), Some("me@example.com"));
        request.consent = true;
        let query = query_of(&authorize_url(AUTH_BASE_URL, &request));
        let get = |key: &str| {
            query
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.as_str())
        };
        assert_eq!(get("client_id"), Some("oaiapp_123"));
        assert_eq!(get("agent_name_hint"), None);
        assert_eq!(get("login_hint"), Some("me@example.com"));
        assert_eq!(get("ext_agent_host_id"), Some("urn:uuid:host"));
        assert_eq!(get("prompt"), Some("consent"));
    }

    #[test]
    fn callback_checks_state_before_anything_else() {
        assert!(matches!(
            parse_callback("code=abc&state=other", "mine"),
            Err(ChatGptError::StateMismatch)
        ));
        assert!(matches!(
            parse_callback("error=access_denied&state=other", "mine"),
            Err(ChatGptError::StateMismatch)
        ));
        match parse_callback(
            "error=access_denied&error_description=declined&state=mine",
            "mine",
        ) {
            Err(ChatGptError::Authorization { error, description }) => {
                assert_eq!(error, "access_denied");
                assert_eq!(description.as_deref(), Some("declined"));
            }
            other => panic!("unexpected {other:?}"),
        }
        assert!(matches!(
            parse_callback("state=mine", "mine"),
            Err(ChatGptError::Callback(_))
        ));
    }

    #[test]
    fn callback_returns_the_code_and_issued_client() {
        let callback = parse_callback(
            "code=the%2Bcode&scope=chatgpt.tokens.use.direct+email&state=mine&client_id=oaiapp_1",
            "mine",
        )
        .unwrap();
        assert_eq!(
            callback,
            Callback {
                code: "the+code".to_string(),
                client_id: Some("oaiapp_1".to_string()),
            }
        );
        let returning = parse_callback("code=c&state=mine", "mine").unwrap();
        assert_eq!(returning.client_id, None);
    }

    #[test]
    fn http_errors_read_every_documented_shape() {
        let oauth = http_error(
            400,
            br#"{"error":"invalid_grant","error_description":"used"}"#,
        );
        assert!(oauth.is_unusable_refresh_token());
        let with_reason = http_error(
            400,
            br#"{"error":"invalid_grant","error_reason":"refresh_token_invalidated","error_description":"A fresh sign-in is required."}"#,
        );
        assert_eq!(
            with_reason.to_string(),
            "OpenAI returned HTTP 400 invalid_grant: A fresh sign-in is required. (refresh_token_invalidated)"
        );
        assert_eq!(
            oauth.to_string(),
            "OpenAI returned HTTP 400 invalid_grant: used"
        );

        let responses = http_error(
            429,
            br#"{"error":{"code":"subscription_sharing_usage_limit_exceeded","message":"limit"}}"#,
        );
        assert!(
            matches!(&responses, ChatGptError::Http { code: Some(code), .. }
            if code == "subscription_sharing_usage_limit_exceeded")
        );
        assert!(!responses.is_unusable_refresh_token());

        let admission = http_error(503, br#"{"detail":"Direct routing unavailable"}"#);
        assert!(admission.is_temporary());
        assert_eq!(
            admission.to_string(),
            "OpenAI returned HTTP 503: Direct routing unavailable"
        );
        assert!(!http_error(401, b"not json").is_temporary());
    }

    #[test]
    fn token_debug_output_leaves_tokens_out() {
        let tokens: TokenResponse = serde_json::from_value(serde_json::json!({
            "access_token": "secret-access",
            "refresh_token": "secret-refresh",
            "id_token": "secret-id",
            "expires_in": 3600,
            "scope": "openid chatgpt.tokens.use.direct",
            "earliest_refresh_at": 1790034000,
        }))
        .unwrap();
        let debug = format!("{tokens:?}");
        assert!(!debug.contains("secret"), "{debug}");
        assert_eq!(tokens.scopes(), ["openid", "chatgpt.tokens.use.direct"]);
        assert_eq!(tokens.earliest_refresh_at_secs(), Some(1790034000));
    }

    mod id_token {
        use super::*;
        use aws_lc_rs::rand::SystemRandom;
        use aws_lc_rs::rsa::KeySize;
        use aws_lc_rs::signature::{KeyPair, RSA_PKCS1_SHA256, RsaKeyPair};
        use serde_json::json;

        const NOW: u64 = 1_790_032_532;

        struct Signer {
            key: RsaKeyPair,
            jwks: Jwks,
        }

        impl Signer {
            fn new() -> Self {
                let key = RsaKeyPair::generate(KeySize::Rsa2048).unwrap();
                let public = key.public_key();
                let jwks = Jwks {
                    keys: vec![
                        Jwk {
                            kid: Some("other".into()),
                            kty: "EC".into(),
                            n: None,
                            e: None,
                        },
                        Jwk {
                            kid: Some("k1".into()),
                            kty: "RSA".into(),
                            n: Some(
                                URL_SAFE_NO_PAD
                                    .encode(public.modulus().big_endian_without_leading_zero()),
                            ),
                            e: Some(
                                URL_SAFE_NO_PAD
                                    .encode(public.exponent().big_endian_without_leading_zero()),
                            ),
                        },
                    ],
                };
                Self { key, jwks }
            }

            fn sign(&self, header: Value, claims: Value) -> String {
                let signed = format!(
                    "{}.{}",
                    URL_SAFE_NO_PAD.encode(header.to_string()),
                    URL_SAFE_NO_PAD.encode(claims.to_string())
                );
                let mut signature = vec![0; self.key.public_modulus_len()];
                self.key
                    .sign(
                        &RSA_PKCS1_SHA256,
                        &SystemRandom::new(),
                        signed.as_bytes(),
                        &mut signature,
                    )
                    .unwrap();
                format!("{signed}.{}", URL_SAFE_NO_PAD.encode(signature))
            }
        }

        fn header() -> Value {
            json!({ "alg": "RS256", "kid": "k1", "typ": "JWT" })
        }

        fn claims() -> Value {
            json!({
                "iss": "https://auth.openai.com",
                "aud": ["oaiapp_1"],
                "sub": "user-123",
                "email": "me@example.com",
                "exp": NOW + 3600,
                "iat": NOW,
                "nonce": "the-nonce",
            })
        }

        fn check(signer: &Signer, token: &str) -> Result<IdClaims, ChatGptError> {
            validate_id_token(token, &signer.jwks, "oaiapp_1", "the-nonce", NOW)
        }

        #[test]
        fn accepts_a_token_signed_by_a_published_key() {
            let signer = Signer::new();
            let claims = check(&signer, &signer.sign(header(), claims())).unwrap();
            assert_eq!(
                claims,
                IdClaims {
                    subject: "user-123".into(),
                    email: Some("me@example.com".into()),
                }
            );
            let mut single_audience = super::id_token::claims();
            single_audience["aud"] = json!("oaiapp_1");
            assert!(check(&signer, &signer.sign(header(), single_audience)).is_ok());
        }

        fn rejection(signer: &Signer, token: &str) -> String {
            match check(signer, token) {
                Err(ChatGptError::InvalidIdToken(message)) => message,
                other => panic!("expected a rejection, got {other:?}"),
            }
        }

        #[test]
        fn rejects_a_tampered_or_foreign_signature() {
            let signer = Signer::new();
            let token = signer.sign(header(), claims());
            let mut parts: Vec<&str> = token.split('.').collect();
            let mut forged = claims();
            forged["sub"] = json!("someone-else");
            let forged_payload = URL_SAFE_NO_PAD.encode(forged.to_string());
            parts[1] = &forged_payload;
            assert_eq!(
                rejection(&signer, &parts.join(".")),
                "signature does not verify"
            );

            let stranger = Signer::new();
            assert_eq!(
                rejection(&signer, &stranger.sign(header(), claims())),
                "signature does not verify"
            );
            assert_eq!(
                rejection(
                    &signer,
                    &signer.sign(json!({ "alg": "RS256", "kid": "k9" }), claims())
                ),
                "signed with a key OpenAI doesn't publish"
            );
            assert_eq!(
                rejection(
                    &signer,
                    &signer.sign(json!({ "alg": "none", "kid": "k1" }), claims())
                ),
                "not signed with RS256"
            );
            assert_eq!(rejection(&signer, "a.b"), "not a JWT");
        }

        #[test]
        fn rejects_wrong_claims() {
            let signer = Signer::new();
            let cases = [
                ("iss", json!("https://evil.example"), "wrong issuer"),
                ("aud", json!(["oaiapp_2"]), "issued for another client"),
                ("exp", json!(NOW - 61), "expired"),
                (
                    "nonce",
                    json!("replayed"),
                    "nonce does not match this sign-in",
                ),
                ("sub", json!(""), "no subject"),
            ];
            for (field, value, message) in cases {
                let mut claims = claims();
                claims[field] = value;
                assert_eq!(
                    rejection(&signer, &signer.sign(header(), claims)),
                    message,
                    "{field}"
                );
            }
            let mut within_leeway = claims();
            within_leeway["exp"] = json!(NOW - 30);
            assert!(check(&signer, &signer.sign(header(), within_leeway)).is_ok());
        }
    }
}
