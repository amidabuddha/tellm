//! `tellm chatgpt login | models | logout [--forget]`: Sign in with ChatGPT
//! from the terminal (DESIGN.md § ChatGPT sign-in). The OAuth client is
//! `tellm_openai::chatgpt`; this module runs the browser flow, keeps the
//! login record in the secret store and serializes token refreshes.

use std::error::Error;
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tellm_openai::chatgpt::{
    self, AuthorizeParams, CALLBACK_PATH, ChatGptAuth, ChatGptError, DYNAMIC_CLIENT_ID, PLAN_SCOPE,
    Pkce, TokenResponse, USAGE_SETTINGS_URL,
};

/// `Send`, so the bot can await a token refresh inside its turn tasks.
type CliResult<T = ()> = Result<T, Box<dyn Error + Send + Sync>>;

/// The secret holding the login record. The record is JSON, kept whole so
/// the client id, identity and rotating tokens always change together.
pub const SECRET_NAME: &str = "chatgpt_login";
/// The app name shown on OpenAI's consent screen at registration.
const AGENT_NAME: &str = "tellm";
/// The docs' example callback port; any free port works if it is taken.
const PREFERRED_PORT: u16 = 1455;
/// How long the browser sign-in may take, as long as a terminal prompt.
const LOGIN_TIMEOUT: Duration = Duration::from_secs(5 * 60);
/// An access token this close to its expiry is refreshed before use.
const REFRESH_MARGIN_SECS: u64 = 5 * 60;
const LOCK_FILE: &str = "chatgpt-refresh.lock";
/// A lock older than this was left by a process that died mid-refresh.
const LOCK_STALE_AFTER: Duration = Duration::from_secs(2 * 60);
const LOCK_WAIT: Duration = Duration::from_secs(60);
const REVOKE_ATTEMPTS: u32 = 3;

pub const USAGE: &str = "tellm chatgpt login | models | logout [--forget]";

/// This host's registration with ChatGPT. The host id stays when the user
/// signs out or forgets the account, as the docs ask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct LoginRecord {
    ext_agent_host_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    registration: Option<Registration>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Registration {
    /// The issued client id (`oaiapp_…`), never `dynamic_agent_client`.
    client_id: String,
    /// The validated ID token's `sub`; `None` while the registration is
    /// pending, saved from the callback before its first code exchange.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    subject: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    email: Option<String>,
    /// Whether the last sign-in granted plan use, kept after sign-out so the
    /// next sign-in knows to ask for consent again.
    #[serde(default)]
    plan_granted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    session: Option<Session>,
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
struct Session {
    access_token: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    refresh_token: Option<String>,
    scopes: Vec<String>,
    /// Unix seconds.
    expires_at: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    earliest_refresh_at: Option<u64>,
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("scopes", &self.scopes)
            .field("expires_at", &self.expires_at)
            .finish_non_exhaustive()
    }
}

impl Session {
    fn from_tokens(tokens: &TokenResponse, now: u64) -> Self {
        Self {
            access_token: tokens.access_token.clone(),
            refresh_token: tokens.refresh_token.clone(),
            scopes: tokens.scopes(),
            // The docs give one hour; assume it if the answer leaves it out.
            expires_at: now + tokens.expires_in.unwrap_or(3600),
            earliest_refresh_at: tokens.earliest_refresh_at_secs(),
        }
    }

    fn has_plan_scope(&self) -> bool {
        self.scopes.iter().any(|scope| scope == PLAN_SCOPE)
    }

    /// The access token, unless it is expired or close enough to expiry to
    /// refresh. A token OpenAI says not to refresh yet is still used.
    fn usable_access_token(&self, now: u64) -> Option<&str> {
        if now >= self.expires_at {
            return None;
        }
        let fresh = now + REFRESH_MARGIN_SECS < self.expires_at;
        let too_early_to_refresh = self.earliest_refresh_at.is_some_and(|at| now < at);
        (fresh || too_early_to_refresh).then_some(self.access_token.as_str())
    }
}

pub async fn run(args: &[String]) -> CliResult {
    match args {
        [action] if action == "login" => login().await,
        [action] if action == "models" => models().await,
        [action] if action == "logout" => logout(false).await,
        [action, flag] if action == "logout" && flag == "--forget" => logout(true).await,
        _ => Err(format!(
            "unknown arguments: chatgpt {}. Usage: {USAGE}",
            args.join(" ")
        )
        .into()),
    }
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

fn load_record() -> CliResult<Option<LoginRecord>> {
    let Some(text) = tellm_config::secrets::get(SECRET_NAME) else {
        return Ok(None);
    };
    serde_json::from_str(&text).map(Some).map_err(|_| {
        format!(
            "the stored ChatGPT login ({SECRET_NAME}) is unreadable; \
             `tellm chatgpt login` replaces it"
        )
        .into()
    })
}

fn save_record(record: &LoginRecord) -> CliResult<tellm_config::secrets::SecretDestination> {
    let text = serde_json::to_string(record)?;
    Ok(tellm_config::secrets::set(SECRET_NAME, &text)?)
}

/// [`signed_in_record`] off the async workers: keychain access blocks, and
/// on macOS can wait for a prompt.
async fn read_signed_in_record() -> CliResult<LoginRecord> {
    tokio::task::spawn_blocking(signed_in_record).await?
}

/// [`save_record`] off the async workers.
async fn write_record(record: LoginRecord) -> CliResult {
    tokio::task::spawn_blocking(move || save_record(&record).map(drop)).await?
}

const PLAN_NOT_GRANTED_ERROR: &str =
    "the ChatGPT sign-in didn't allow plan use; run `tellm chatgpt login` to allow it";

fn require_plan_granted(record: &LoginRecord) -> CliResult<()> {
    if record
        .registration
        .as_ref()
        .is_some_and(|registration| registration.plan_granted)
    {
        Ok(())
    } else {
        Err(PLAN_NOT_GRANTED_ERROR.into())
    }
}

/// The access token a chat on the ChatGPT plan sends, refreshed first when
/// it is expired or about to be. Reuses the initial validated record on the
/// fresh-token path (one secret read) and rechecks plan permission after
/// rereading under the refresh lock. The error says what to do in a sentence
/// the chat can show.
pub async fn plan_access_token() -> Result<String, String> {
    let record = read_signed_in_record()
        .await
        .map_err(|error| error.to_string())?;
    fresh_access_token_from(
        &ChatGptAuth::default(),
        record,
        || tellm_config::config_dir().map_err(Into::into),
        read_signed_in_record,
        write_record,
    )
    .await
    .map_err(|error| error.to_string())
}

/// The record and registration of a signed-in account, or the error that
/// tells the user what to run.
fn signed_in_record() -> CliResult<LoginRecord> {
    let record = load_record()?;
    match record
        .as_ref()
        .and_then(|record| record.registration.as_ref())
    {
        Some(registration) if registration.session.is_some() => Ok(record.expect("checked above")),
        // A registration without a subject never finished its first sign-in.
        Some(registration) if registration.subject.is_some() => {
            Err("signed out of ChatGPT; run `tellm chatgpt login`".into())
        }
        _ => Err("not signed in to ChatGPT; run `tellm chatgpt login`".into()),
    }
}

async fn login() -> CliResult {
    let mut record = match load_record() {
        Ok(Some(record)) => record,
        Ok(None) => LoginRecord {
            ext_agent_host_id: chatgpt::new_host_id(),
            registration: None,
        },
        Err(error) => {
            println!("{error}. Starting a new registration.");
            LoginRecord {
                ext_agent_host_id: chatgpt::new_host_id(),
                registration: None,
            }
        }
    };
    // The docs ask for the host id to be persisted before the first sign-in.
    save_record(&record)?;

    let auth = ChatGptAuth::default();
    let mut refused_once = false;
    let signed_in = loop {
        match authorize(&auth, &mut record).await? {
            Attempt::SignedIn(signed_in) => break signed_in,
            // A code can be refused after its registration succeeded; the docs
            // and OpenAI's reference client start one fresh authorization with
            // the issued client id, which registers no second app.
            Attempt::CodeRefused(error) if !refused_once && record.registration.is_some() => {
                refused_once = true;
                println!(
                    "OpenAI refused the sign-in code ({error}). Signing in once more with \
                     the registration it just created; this time there is no consent screen."
                );
            }
            Attempt::CodeRefused(error) => {
                return Err(format!(
                    "OpenAI refused the sign-in code ({error}); run `tellm chatgpt login` again"
                )
                .into());
            }
        }
    };
    let SignedIn {
        client_id,
        tokens,
        nonce,
    } = signed_in;

    let id_token = tokens
        .id_token
        .as_deref()
        .ok_or("OpenAI returned no ID token")?;
    let jwks = auth.jwks().await?;
    let claims = chatgpt::validate_id_token(id_token, &jwks, &client_id, &nonce, now_secs())?;
    let registration = record.registration.as_ref();
    if let Some(subject) = registration.and_then(|r| r.subject.as_deref())
        && subject != claims.subject
    {
        return Err(format!(
            "you signed in as a different ChatGPT account than the one this tellm is \
             registered to ({}). Sign in with that account, or run \
             `tellm chatgpt logout --forget` to register another one",
            registration
                .and_then(|r| r.email.as_deref())
                .unwrap_or("unknown email")
        )
        .into());
    }

    let session = Session::from_tokens(&tokens, now_secs());
    let plan_granted = session.has_plan_scope();
    let email = claims.email.clone();
    record.registration = Some(Registration {
        client_id,
        subject: Some(claims.subject),
        email: email.clone(),
        plan_granted,
        session: Some(session),
    });
    let destination = {
        // A refresh running elsewhere must not write its older session over
        // this one.
        let _lock = RefreshLock::acquire(&tellm_config::config_dir()?).await?;
        save_record(&record)?
    };

    println!(
        "Signed in to ChatGPT as {}. Login stored in {}.",
        email.as_deref().unwrap_or("an account without an email"),
        destination.location_label()
    );
    if plan_granted {
        println!("ChatGPT plan use is allowed. `tellm chatgpt models` lists your models.");
    } else {
        println!(
            "ChatGPT plan use was not allowed, so tellm can't use your plan. \
             Run `tellm chatgpt login` again to allow it."
        );
    }
    Ok(())
}

/// One browser authorization and its code exchange.
enum Attempt {
    SignedIn(SignedIn),
    /// The token endpoint answered `invalid_grant` for the code.
    CodeRefused(ChatGptError),
}

struct SignedIn {
    client_id: String,
    tokens: TokenResponse,
    /// The nonce this attempt sent, for the ID-token check.
    nonce: String,
}

/// Runs one authorization in the browser and exchanges its code. A new
/// registration's issued client id is saved before the exchange, so a
/// refused code is retried with it instead of registering again.
async fn authorize(auth: &ChatGptAuth, record: &mut LoginRecord) -> CliResult<Attempt> {
    let listener = TcpListener::bind(("127.0.0.1", PREFERRED_PORT))
        .or_else(|_| TcpListener::bind(("127.0.0.1", 0)))?;
    let redirect_uri = format!(
        "http://127.0.0.1:{}{CALLBACK_PATH}",
        listener.local_addr()?.port()
    );
    let state = chatgpt::random_token();
    let nonce = chatgpt::random_token();
    let pkce = Pkce::generate();
    let registration = record.registration.as_ref();
    let url = chatgpt::authorize_url(
        auth.auth_base(),
        &AuthorizeParams {
            client_id: registration.map(|r| r.client_id.as_str()),
            agent_name: AGENT_NAME,
            host_id: &record.ext_agent_host_id,
            login_hint: registration.and_then(|r| r.email.as_deref()),
            redirect_uri: &redirect_uri,
            state: &state,
            nonce: &nonce,
            code_challenge: &pkce.challenge,
            // Only a completed sign-in that didn't grant plan use asks again.
            consent: registration.is_some_and(|r| r.subject.is_some() && !r.plan_granted),
        },
    );

    println!("Sign in with ChatGPT in your browser. If it doesn't open, visit:\n\n{url}\n");
    if !open_browser(&url) {
        println!("Couldn't open a browser; open the link above yourself.");
    }
    println!("Waiting up to five minutes for the sign-in to finish…");
    let query =
        tokio::task::spawn_blocking(move || wait_for_callback(&listener, LOGIN_TIMEOUT)).await??;
    let callback = chatgpt::parse_callback(&query, &state).map_err(|error| match error {
        ChatGptError::Authorization { error, .. } if error == "access_denied" => {
            "sign-in was declined in the browser".into()
        }
        other => Box::<dyn Error + Send + Sync>::from(other),
    })?;
    let client_id = issued_client_id(
        registration.map(|r| r.client_id.as_str()),
        callback.client_id.as_deref(),
    )?;
    if record.registration.is_none() {
        record.registration = Some(Registration {
            client_id: client_id.clone(),
            subject: None,
            email: None,
            plan_granted: false,
            session: None,
        });
        save_record(record)?;
    }

    match auth
        .exchange_code(&client_id, &callback.code, &pkce.verifier, &redirect_uri)
        .await
    {
        Ok(tokens) => Ok(Attempt::SignedIn(SignedIn {
            client_id,
            tokens,
            nonce,
        })),
        Err(error) if is_invalid_grant(&error) => Ok(Attempt::CodeRefused(error)),
        Err(error) => Err(error.into()),
    }
}

fn is_invalid_grant(error: &ChatGptError) -> bool {
    matches!(error, ChatGptError::Http { code: Some(code), .. } if code == "invalid_grant")
}

/// The client id this sign-in exchanges its code with: the one issued at
/// registration, never `dynamic_agent_client`, and on a returning sign-in
/// the saved one, which the callback may repeat but must not change.
fn issued_client_id(saved: Option<&str>, from_callback: Option<&str>) -> CliResult<String> {
    match (saved, from_callback) {
        (None, Some(issued)) if issued != DYNAMIC_CLIENT_ID => Ok(issued.to_string()),
        (None, _) => Err("registration incomplete: OpenAI returned no client id".into()),
        (Some(saved), None) => Ok(saved.to_string()),
        (Some(saved), Some(issued)) if issued == saved => Ok(saved.to_string()),
        (Some(_), Some(_)) => Err(
            "OpenAI returned a different client id for this registration; nothing was saved".into(),
        ),
    }
}

fn open_browser(url: &str) -> bool {
    #[cfg(target_os = "macos")]
    let mut command = {
        let mut command = std::process::Command::new("open");
        command.arg(url);
        command
    };
    #[cfg(windows)]
    let mut command = {
        // `start` would split the URL at `&`; the URL handler takes it whole.
        let mut command = std::process::Command::new("rundll32");
        command.args(["url.dll,FileProtocolHandler", url]);
        command
    };
    #[cfg(all(unix, not(target_os = "macos")))]
    let mut command = {
        let mut command = std::process::Command::new("xdg-open");
        command.arg(url);
        command
    };
    command
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .is_ok()
}

const CALLBACK_PAGE: &str = "<!doctype html><meta charset=utf-8><title>tellm</title>\
<p>tellm received the ChatGPT sign-in. You can close this tab and return to the terminal.</p>";

/// Answers requests on the loopback listener until the callback arrives,
/// and returns its query string. Other paths, such as a favicon request,
/// get a 404 and the wait goes on.
fn wait_for_callback(listener: &TcpListener, timeout: Duration) -> Result<String, String> {
    listener
        .set_nonblocking(true)
        .map_err(|error| error.to_string())?;
    let deadline = Instant::now() + timeout;
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                if let Some(query) = answer_request(stream) {
                    return Ok(query);
                }
            }
            Err(error) if error.kind() == ErrorKind::WouldBlock => {
                if Instant::now() >= deadline {
                    return Err("the browser sign-in didn't finish within five minutes".to_string());
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(error) => return Err(error.to_string()),
        }
    }
}

/// Reads one request; returns the query when it is the callback.
fn answer_request(mut stream: TcpStream) -> Option<String> {
    stream.set_nonblocking(false).ok()?;
    stream.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 4096];
    while !buffer.windows(4).any(|window| window == b"\r\n\r\n") && buffer.len() < 16 * 1024 {
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(read) => buffer.extend_from_slice(&chunk[..read]),
        }
    }
    let head = String::from_utf8_lossy(&buffer);
    let target = head
        .lines()
        .next()
        .and_then(|line| line.strip_prefix("GET "))
        .and_then(|rest| rest.split(' ').next())
        .unwrap_or_default();
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    if path == CALLBACK_PATH {
        respond(&mut stream, "200 OK", CALLBACK_PAGE);
        Some(query.to_string())
    } else {
        respond(&mut stream, "404 Not Found", "");
        None
    }
}

fn respond(stream: &mut TcpStream, status: &str, body: &str) {
    let response = format!(
        "HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(response.as_bytes());
}

async fn models() -> CliResult {
    let record = read_signed_in_record().await?;
    let registration = record.registration.as_ref().expect("signed in");
    let email = registration
        .email
        .as_deref()
        .unwrap_or("unknown email")
        .to_string();
    if !registration.plan_granted {
        println!(
            "Signed in to ChatGPT as {email}, but plan use was not allowed. \
             Run `tellm chatgpt login` to allow it."
        );
        return Ok(());
    }
    let auth = ChatGptAuth::default();
    let access_token = fresh_access_token_from(
        &auth,
        record,
        || tellm_config::config_dir().map_err(Into::into),
        read_signed_in_record,
        write_record,
    )
    .await?;
    let models = auth
        .list_models(&access_token)
        .await
        .map_err(plan_error_message)?;
    if models.is_empty() {
        println!("Signed in to ChatGPT as {email}. OpenAI lists no models for this account.");
        return Ok(());
    }
    println!("Signed in to ChatGPT as {email}. Models for this account:");
    for model in models {
        if model.display_name == model.slug {
            println!("  {}", model.slug);
        } else {
            println!("  {} ({})", model.display_name, model.slug);
        }
    }
    Ok(())
}

/// Spells out the plan errors the docs give a recovery for.
fn plan_error_message(error: ChatGptError) -> Box<dyn Error + Send + Sync> {
    let ChatGptError::Http {
        code: Some(code), ..
    } = &error
    else {
        return error.into();
    };
    let advice = match code.as_str() {
        "subscription_sharing_user_not_eligible" => {
            "this ChatGPT account or plan can't be used from other apps"
        }
        "subscription_sharing_usage_limit_exceeded" => {
            return format!("ChatGPT plan usage limit reached; see {USAGE_SETTINGS_URL} ({error})")
                .into();
        }
        "subscription_sharing_invalid_user" => {
            "OpenAI couldn't validate this sign-in; run `tellm chatgpt login`"
        }
        _ => return error.into(),
    };
    format!("{advice} ({error})").into()
}

/// Resolves a usable plan access token from an already-validated `initial`
/// sign-in record, refreshing only when expired or near expiry. Refreshes
/// are serialized across tellm processes with [`RefreshLock`], because each
/// refresh rotates the refresh token and a second use of the old one fails.
/// Plan permission is checked on the record actually used (both initially
/// and after rereading under the lock or refreshing).
async fn fresh_access_token_from<D, R, RFut, W, WFut>(
    auth: &ChatGptAuth,
    initial: LoginRecord,
    lock_dir: D,
    mut read_record: R,
    mut write_record: W,
) -> CliResult<String>
where
    D: FnOnce() -> CliResult<PathBuf>,
    R: FnMut() -> RFut,
    RFut: std::future::Future<Output = CliResult<LoginRecord>>,
    W: FnMut(LoginRecord) -> WFut,
    WFut: std::future::Future<Output = CliResult>,
{
    require_plan_granted(&initial)?;
    if let Some(token) = usable_token(&initial) {
        return Ok(token);
    }
    let lock_dir = lock_dir()?;
    let _lock = RefreshLock::acquire(&lock_dir).await?;
    // Another process, or another chat of this one, may have refreshed or
    // re-signed-in while this one waited; recheck plan permission on the
    // record actually used.
    let mut record = read_record().await?;
    require_plan_granted(&record)?;
    if let Some(token) = usable_token(&record) {
        return Ok(token);
    }
    let registration = record.registration.as_mut().expect("signed in");
    let session = registration.session.as_ref().expect("signed in");
    let Some(refresh_token) = session.refresh_token.clone() else {
        return Err("the ChatGPT sign-in expired; run `tellm chatgpt login`".into());
    };
    match auth.refresh(&registration.client_id, &refresh_token).await {
        Ok(tokens) => {
            let mut session = Session::from_tokens(&tokens, now_secs());
            // Checked 2026-12-21 against developers.openai.com/siwc/token-sharing-open-source
            // (sign-in and token-reference): a refresh response without a new
            // refresh_token leaves the current one in place. If `scope` is
            // omitted, the prior granted scopes and plan permission carry over;
            // an explicit `scope` field (even empty) replaces them and updates
            // `plan_granted`, preventing use if `chatgpt.tokens.use.direct` is
            // no longer present.
            if session.refresh_token.is_none() {
                session.refresh_token = Some(refresh_token);
            }
            if tokens.scope.is_none() {
                session
                    .scopes
                    .clone_from(&registration.session.as_ref().expect("signed in").scopes);
            } else {
                registration.plan_granted = session.has_plan_scope();
            }
            let token = session.access_token.clone();
            let granted = registration.plan_granted;
            registration.session = Some(session);
            write_record(record).await?;
            if !granted {
                return Err(PLAN_NOT_GRANTED_ERROR.into());
            }
            Ok(token)
        }
        Err(error) if error.is_unusable_refresh_token() => {
            registration.session = None;
            write_record(record).await?;
            Err(format!("the ChatGPT sign-in ended ({error}); run `tellm chatgpt login`").into())
        }
        Err(error) => Err(error.into()),
    }
}

fn usable_token(record: &LoginRecord) -> Option<String> {
    record
        .registration
        .as_ref()?
        .session
        .as_ref()?
        .usable_access_token(now_secs())
        .map(str::to_string)
}

async fn logout(forget: bool) -> CliResult {
    let _lock = RefreshLock::acquire(&tellm_config::config_dir()?).await?;
    let Some(mut record) = load_record()? else {
        println!("Not signed in to ChatGPT.");
        return Ok(());
    };
    let Some(registration) = record.registration.as_mut() else {
        println!("Not signed in to ChatGPT.");
        return Ok(());
    };
    let revoked = match registration.session.take() {
        Some(Session {
            refresh_token: Some(refresh_token),
            ..
        }) => revoke(&registration.client_id, &refresh_token).await,
        _ => true,
    };
    let email = registration.email.clone();
    if forget {
        record.registration = None;
    }
    save_record(&record)?;

    let account = email.as_deref().unwrap_or("ChatGPT");
    if forget {
        println!(
            "Signed out of {account} and forgot the registration; \
             the next `tellm chatgpt login` registers again."
        );
    } else {
        println!("Signed out of {account}.");
    }
    if !revoked {
        println!(
            "OpenAI didn't confirm the sign-out. To be sure, disconnect tellm in \
             ChatGPT Settings → Apps."
        );
    }
    Ok(())
}

/// Revokes the refresh token, retrying a temporary failure with backoff.
async fn revoke(client_id: &str, refresh_token: &str) -> bool {
    let auth = ChatGptAuth::default();
    for attempt in 1..=REVOKE_ATTEMPTS {
        match auth.revoke(client_id, refresh_token).await {
            Ok(()) => return true,
            Err(error) if error.is_temporary() && attempt < REVOKE_ATTEMPTS => {
                tokio::time::sleep(Duration::from_secs(u64::from(attempt))).await;
            }
            Err(error) => {
                log::warn!(target: "tellm::chatgpt", "revocation failed error=\"{error}\"");
                return false;
            }
        }
    }
    false
}

/// A lock file beside the config that serializes refreshes and sign-out
/// across tellm processes. It is removed on drop; one left by a process
/// that died is taken over once it is older than [`LOCK_STALE_AFTER`].
struct RefreshLock {
    path: PathBuf,
}

impl RefreshLock {
    async fn acquire(dir: &Path) -> CliResult<Self> {
        Self::acquire_with(dir, LOCK_WAIT, LOCK_STALE_AFTER).await
    }

    async fn acquire_with(dir: &Path, wait: Duration, stale_after: Duration) -> CliResult<Self> {
        fs::create_dir_all(dir)?;
        let path = dir.join(LOCK_FILE);
        let deadline = Instant::now() + wait;
        loop {
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(mut file) => {
                    let _ = write!(file, "{}", std::process::id());
                    return Ok(Self { path });
                }
                Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                    let stale = fs::metadata(&path)
                        .and_then(|metadata| metadata.modified())
                        .ok()
                        .and_then(|modified| modified.elapsed().ok())
                        .is_some_and(|age| age > stale_after);
                    if stale {
                        let _ = fs::remove_file(&path);
                        continue;
                    }
                    if Instant::now() >= deadline {
                        return Err(format!(
                            "another tellm is refreshing the ChatGPT sign-in; \
                             if none is running, delete {}",
                            path.display()
                        )
                        .into());
                    }
                    tokio::time::sleep(Duration::from_millis(200)).await;
                }
                Err(error) => return Err(error.into()),
            }
        }
    }
}

impl Drop for RefreshLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session(expires_at: u64, earliest_refresh_at: Option<u64>) -> Session {
        Session {
            access_token: "access".into(),
            refresh_token: Some("refresh".into()),
            scopes: vec![PLAN_SCOPE.into()],
            expires_at,
            earliest_refresh_at,
        }
    }

    #[test]
    fn access_tokens_are_refreshed_shortly_before_expiry() {
        let now = 1_000_000;
        assert_eq!(
            session(now + 3600, None).usable_access_token(now),
            Some("access")
        );
        assert_eq!(session(now + 60, None).usable_access_token(now), None);
        assert_eq!(session(now, None).usable_access_token(now), None);
        // Not yet allowed to refresh: keep using the still-valid token.
        assert_eq!(
            session(now + 60, Some(now + 30)).usable_access_token(now),
            Some("access")
        );
        assert_eq!(
            session(now - 1, Some(now + 30)).usable_access_token(now),
            None
        );
    }

    #[test]
    fn sessions_come_from_the_token_response() {
        let tokens: TokenResponse = serde_json::from_value(serde_json::json!({
            "access_token": "a",
            "refresh_token": "r",
            "expires_in": 3600,
            "scope": "openid chatgpt.tokens.use.direct",
        }))
        .unwrap();
        let session = Session::from_tokens(&tokens, 100);
        assert_eq!(session.expires_at, 3700);
        assert!(session.has_plan_scope());
        assert!(!format!("{session:?}").contains("\"a\""));

        let without_plan: TokenResponse = serde_json::from_value(serde_json::json!({
            "access_token": "a", "scope": "openid email"
        }))
        .unwrap();
        let session = Session::from_tokens(&without_plan, 100);
        assert!(!session.has_plan_scope());
        assert_eq!(session.expires_at, 3700);
    }

    #[test]
    fn the_record_round_trips_and_omits_what_is_absent() {
        let record = LoginRecord {
            ext_agent_host_id: "urn:uuid:host".into(),
            registration: Some(Registration {
                client_id: "oaiapp_1".into(),
                subject: Some("sub".into()),
                email: Some("me@example.com".into()),
                plan_granted: true,
                session: Some(session(10, None)),
            }),
        };
        let text = serde_json::to_string(&record).unwrap();
        assert_eq!(serde_json::from_str::<LoginRecord>(&text).unwrap(), record);

        let bare = LoginRecord {
            ext_agent_host_id: "urn:uuid:host".into(),
            registration: None,
        };
        assert_eq!(
            serde_json::to_string(&bare).unwrap(),
            r#"{"ext_agent_host_id":"urn:uuid:host"}"#
        );
    }

    #[test]
    fn the_exchange_uses_the_issued_client_id() {
        assert_eq!(
            issued_client_id(None, Some("oaiapp_1")).unwrap(),
            "oaiapp_1"
        );
        assert!(issued_client_id(None, None).is_err());
        assert!(issued_client_id(None, Some(DYNAMIC_CLIENT_ID)).is_err());
        assert_eq!(
            issued_client_id(Some("oaiapp_1"), None).unwrap(),
            "oaiapp_1"
        );
        assert_eq!(
            issued_client_id(Some("oaiapp_1"), Some("oaiapp_1")).unwrap(),
            "oaiapp_1"
        );
        assert!(issued_client_id(Some("oaiapp_1"), Some("oaiapp_2")).is_err());
    }

    fn send(port: u16, request: &str) -> String {
        let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        response
    }

    #[test]
    fn the_listener_returns_the_callback_query_and_skips_other_paths() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let waiter =
            std::thread::spawn(move || wait_for_callback(&listener, Duration::from_secs(10)));

        let favicon = send(port, "GET /favicon.ico HTTP/1.1\r\nHost: x\r\n\r\n");
        assert!(favicon.starts_with("HTTP/1.1 404"), "{favicon}");
        let callback = send(
            port,
            "GET /auth/callback?code=c&state=s HTTP/1.1\r\nHost: x\r\n\r\n",
        );
        assert!(callback.starts_with("HTTP/1.1 200"), "{callback}");
        assert!(callback.contains("return to the terminal"));

        assert_eq!(waiter.join().unwrap().unwrap(), "code=c&state=s");
    }

    #[test]
    fn the_listener_gives_up_after_its_timeout() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let error = wait_for_callback(&listener, Duration::from_millis(100)).unwrap_err();
        assert!(error.contains("five minutes"), "{error}");
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tellm-chatgpt-{name}-{}-{}",
            std::process::id(),
            chatgpt::random_token()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[tokio::test]
    async fn the_refresh_lock_is_exclusive_until_dropped() {
        let dir = temp_dir("lock");
        let held = RefreshLock::acquire(&dir).await.unwrap();
        let blocked =
            RefreshLock::acquire_with(&dir, Duration::from_millis(300), Duration::from_secs(60))
                .await;
        assert!(blocked.is_err());
        drop(held);
        assert!(!dir.join(LOCK_FILE).exists());
        let again = RefreshLock::acquire(&dir).await.unwrap();
        drop(again);
        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn a_stale_refresh_lock_is_taken_over() {
        let dir = temp_dir("stale");
        fs::write(dir.join(LOCK_FILE), "12345").unwrap();
        std::thread::sleep(Duration::from_millis(50));
        let lock =
            RefreshLock::acquire_with(&dir, Duration::from_millis(100), Duration::from_millis(10))
                .await
                .unwrap();
        drop(lock);
        fs::remove_dir_all(dir).unwrap();
    }

    fn signed_in_test_record(
        access_token: &str,
        refresh_token: Option<&str>,
        expires_at: u64,
        plan_granted: bool,
    ) -> LoginRecord {
        LoginRecord {
            ext_agent_host_id: "urn:uuid:test-host".into(),
            registration: Some(Registration {
                client_id: "oaiapp_test".into(),
                subject: Some("sub-1".into()),
                email: Some("me@example.com".into()),
                plan_granted,
                session: Some(Session {
                    access_token: access_token.into(),
                    refresh_token: refresh_token.map(str::to_string),
                    scopes: if plan_granted {
                        vec!["openid".into(), PLAN_SCOPE.into()]
                    } else {
                        vec!["openid".into()]
                    },
                    expires_at,
                    earliest_refresh_at: None,
                }),
            }),
        }
    }

    #[tokio::test]
    async fn fresh_plan_token_uses_initial_record_with_one_read_and_no_refresh() {
        let dir = temp_dir("fresh-one-read");
        let auth_server = tellm_test_support::MockHttpServer::start(Vec::new());
        let auth = ChatGptAuth::with_base_urls(auth_server.base_url(), auth_server.base_url());

        let store = std::sync::Arc::new(std::sync::Mutex::new(signed_in_test_record(
            "fresh-token",
            Some("r1"),
            now_secs() + 3600,
            true,
        )));
        let reads = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let writes = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));

        let read_once = || {
            reads.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            store.lock().unwrap().clone()
        };
        let initial = read_once();
        let reads_clone = std::sync::Arc::clone(&reads);
        let store_r = std::sync::Arc::clone(&store);
        let writes_clone = std::sync::Arc::clone(&writes);
        let store_w = std::sync::Arc::clone(&store);

        let token = fresh_access_token_from(
            &auth,
            initial,
            || Ok(dir.clone()),
            move || {
                reads_clone.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                let rec = store_r.lock().unwrap().clone();
                async move { Ok(rec) }
            },
            move |rec| {
                writes_clone.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                *store_w.lock().unwrap() = rec;
                async { Ok(()) }
            },
        )
        .await
        .unwrap();

        assert_eq!(token, "fresh-token");
        assert_eq!(
            reads.load(std::sync::atomic::Ordering::Acquire),
            1,
            "fresh-token path must perform only the initial read"
        );
        assert_eq!(writes.load(std::sync::atomic::Ordering::Acquire), 0);
        assert!(auth_server.requests().is_empty());
        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn concurrent_refresh_rotates_once_and_second_waiter_reuses_reread_token() {
        let dir = temp_dir("concurrent-refresh");
        let auth_server = tellm_test_support::MockHttpServer::start(vec![
            tellm_test_support::MockResponse::json(
                200,
                serde_json::json!({
                    "access_token": "rotated-access",
                    "refresh_token": "r2",
                    "expires_in": 3600,
                    "scope": format!("openid {PLAN_SCOPE}")
                }),
            )
            .then_bytes(Duration::from_millis(80), Vec::new()),
        ]);
        let store = std::sync::Arc::new(std::sync::Mutex::new(signed_in_test_record(
            "expired-access",
            Some("r1"),
            now_secs().saturating_sub(60),
            true,
        )));
        let writes = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));

        let run_caller = || {
            let auth = ChatGptAuth::with_base_urls(auth_server.base_url(), auth_server.base_url());
            let initial = store.lock().unwrap().clone();
            let dir = dir.clone();
            let store_r = std::sync::Arc::clone(&store);
            let store_w = std::sync::Arc::clone(&store);
            let writes = std::sync::Arc::clone(&writes);
            async move {
                fresh_access_token_from(
                    &auth,
                    initial,
                    || Ok(dir),
                    move || {
                        let rec = store_r.lock().unwrap().clone();
                        async move { Ok(rec) }
                    },
                    move |rec| {
                        writes.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                        *store_w.lock().unwrap() = rec;
                        async { Ok(()) }
                    },
                )
                .await
            }
        };

        let (t1, t2) = tokio::join!(run_caller(), run_caller());
        assert_eq!(t1.unwrap(), "rotated-access");
        assert_eq!(t2.unwrap(), "rotated-access");
        assert_eq!(
            auth_server.requests().len(),
            1,
            "second waiter must observe the rotated token on reread under RefreshLock"
        );
        assert_eq!(writes.load(std::sync::atomic::Ordering::Acquire), 1);
        let saved = store.lock().unwrap().clone();
        assert_eq!(
            saved
                .registration
                .unwrap()
                .session
                .unwrap()
                .refresh_token
                .as_deref(),
            Some("r2")
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn changed_plan_grant_under_lock_or_on_refresh_is_refused() {
        let dir = temp_dir("changed-grant");
        // Case 1: initial record allowed plan use (expired), but reread under
        // RefreshLock reveals a newer login without plan permission.
        let auth_server = tellm_test_support::MockHttpServer::start(Vec::new());
        let auth = ChatGptAuth::with_base_urls(auth_server.base_url(), auth_server.base_url());
        let initial = signed_in_test_record("old", Some("r1"), now_secs().saturating_sub(10), true);
        let reread = signed_in_test_record("new-no-plan", Some("r2"), now_secs() + 3600, false);

        let err = fresh_access_token_from(
            &auth,
            initial,
            || Ok(dir.clone()),
            move || {
                let rec = reread.clone();
                async move { Ok(rec) }
            },
            |_rec| async { Ok(()) },
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("didn't allow plan use"), "{err}");
        assert!(
            auth_server.requests().is_empty(),
            "revoked grant on reread must not refresh or return the token"
        );

        // Case 2: refresh response drops the plan scope -> record updated to
        // plan_granted=false and access refused.
        let auth_server2 = tellm_test_support::MockHttpServer::start(vec![
            tellm_test_support::MockResponse::json(
                200,
                serde_json::json!({
                    "access_token": "refreshed-no-plan",
                    "refresh_token": "r3",
                    "expires_in": 3600,
                    "scope": "openid email"
                }),
            ),
        ]);
        let auth2 = ChatGptAuth::with_base_urls(auth_server2.base_url(), auth_server2.base_url());
        let store = std::sync::Arc::new(std::sync::Mutex::new(signed_in_test_record(
            "old",
            Some("r1"),
            now_secs().saturating_sub(10),
            true,
        )));
        let initial = store.lock().unwrap().clone();
        let store_r = std::sync::Arc::clone(&store);
        let store_w = std::sync::Arc::clone(&store);
        let err = fresh_access_token_from(
            &auth2,
            initial,
            || Ok(dir.clone()),
            move || {
                let rec = store_r.lock().unwrap().clone();
                async move { Ok(rec) }
            },
            move |rec| {
                *store_w.lock().unwrap() = rec;
                async { Ok(()) }
            },
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("didn't allow plan use"), "{err}");
        let saved = store.lock().unwrap().clone();
        let reg = saved.registration.unwrap();
        assert!(!reg.plan_granted);
        assert_eq!(reg.session.unwrap().refresh_token.as_deref(), Some("r3"));

        // Case 3: unusable refresh token clears the session while preserving registration.
        let auth_server3 = tellm_test_support::MockHttpServer::start(vec![
            tellm_test_support::MockResponse::json(
                400,
                serde_json::json!({ "error": "invalid_grant" }),
            ),
        ]);
        let auth3 = ChatGptAuth::with_base_urls(auth_server3.base_url(), auth_server3.base_url());
        let store3 = std::sync::Arc::new(std::sync::Mutex::new(signed_in_test_record(
            "old",
            Some("dead"),
            now_secs().saturating_sub(10),
            true,
        )));
        let initial3 = store3.lock().unwrap().clone();
        let store3_r = std::sync::Arc::clone(&store3);
        let store3_w = std::sync::Arc::clone(&store3);
        let err = fresh_access_token_from(
            &auth3,
            initial3,
            || Ok(dir.clone()),
            move || {
                let rec = store3_r.lock().unwrap().clone();
                async move { Ok(rec) }
            },
            move |rec| {
                *store3_w.lock().unwrap() = rec;
                async { Ok(()) }
            },
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("sign-in ended"), "{err}");
        let saved3 = store3.lock().unwrap().clone();
        assert!(saved3.registration.as_ref().unwrap().session.is_none());
        assert_eq!(
            saved3.registration.as_ref().unwrap().client_id,
            "oaiapp_test"
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn refresh_distinguishes_omitted_scope_from_explicit_empty_or_changed_scope() {
        let dir = temp_dir("refresh-scope");

        // Case A: omitted `scope` preserves prior scopes and plan_granted=true.
        let omitted_server = tellm_test_support::MockHttpServer::start(vec![
            tellm_test_support::MockResponse::json(
                200,
                serde_json::json!({
                    "access_token": "omitted-scope-token",
                    "refresh_token": "r2",
                    "expires_in": 3600
                }),
            ),
        ]);
        let omitted_auth =
            ChatGptAuth::with_base_urls(omitted_server.base_url(), omitted_server.base_url());
        let omitted_store = std::sync::Arc::new(std::sync::Mutex::new(signed_in_test_record(
            "old",
            Some("r1"),
            now_secs().saturating_sub(10),
            true,
        )));
        let initial = omitted_store.lock().unwrap().clone();
        let store_r = std::sync::Arc::clone(&omitted_store);
        let store_w = std::sync::Arc::clone(&omitted_store);
        let token = fresh_access_token_from(
            &omitted_auth,
            initial,
            || Ok(dir.clone()),
            move || {
                let rec = store_r.lock().unwrap().clone();
                async move { Ok(rec) }
            },
            move |rec| {
                *store_w.lock().unwrap() = rec;
                async { Ok(()) }
            },
        )
        .await
        .expect("omitted scope should preserve prior grant");
        assert_eq!(token, "omitted-scope-token");
        let omitted_reg = omitted_store.lock().unwrap().registration.clone().unwrap();
        assert!(omitted_reg.plan_granted);
        assert_eq!(
            omitted_reg.session.unwrap().scopes,
            vec!["openid".to_string(), PLAN_SCOPE.to_string()]
        );

        // Case B & C: explicit empty or whitespace-only `scope` replaces scopes,
        // clears plan_granted, persists the rotated refresh token, and refuses use.
        for (idx, explicit_scope) in ["", "   "].into_iter().enumerate() {
            let server = tellm_test_support::MockHttpServer::start(vec![
                tellm_test_support::MockResponse::json(
                    200,
                    serde_json::json!({
                        "access_token": format!("empty-scope-token-{idx}"),
                        "refresh_token": format!("r-empty-{idx}"),
                        "expires_in": 3600,
                        "scope": explicit_scope
                    }),
                ),
            ]);
            let auth = ChatGptAuth::with_base_urls(server.base_url(), server.base_url());
            let store = std::sync::Arc::new(std::sync::Mutex::new(signed_in_test_record(
                "old",
                Some("r1"),
                now_secs().saturating_sub(10),
                true,
            )));
            let initial = store.lock().unwrap().clone();
            let store_r = std::sync::Arc::clone(&store);
            let store_w = std::sync::Arc::clone(&store);
            let err = fresh_access_token_from(
                &auth,
                initial,
                || Ok(dir.clone()),
                move || {
                    let rec = store_r.lock().unwrap().clone();
                    async move { Ok(rec) }
                },
                move |rec| {
                    *store_w.lock().unwrap() = rec;
                    async { Ok(()) }
                },
            )
            .await
            .expect_err("explicit empty scope must revoke plan permission");
            assert!(err.to_string().contains("didn't allow plan use"), "{err}");
            let reg = store.lock().unwrap().registration.clone().unwrap();
            assert!(!reg.plan_granted, "plan_granted must become false");
            let session = reg.session.unwrap();
            assert!(session.scopes.is_empty(), "scopes must be cleared");
            assert_eq!(
                session.refresh_token.as_deref(),
                Some(format!("r-empty-{idx}").as_str())
            );
        }

        fs::remove_dir_all(dir).unwrap();
    }
}
