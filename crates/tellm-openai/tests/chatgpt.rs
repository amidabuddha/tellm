use serde_json::json;
use tellm_openai::chatgpt::{ChatGptAuth, ChatGptError, PlanModel};
use tellm_test_support::{MockHttpServer, MockResponse, RecordedRequest};

fn form(request: &RecordedRequest) -> Vec<(String, String)> {
    assert_eq!(
        request.header("content-type"),
        Some("application/x-www-form-urlencoded")
    );
    url::form_urlencoded::parse(&request.body)
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect()
}

fn pairs(expected: &[(&str, &str)]) -> Vec<(String, String)> {
    expected
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn token_body() -> serde_json::Value {
    json!({
        "access_token": "access-1",
        "refresh_token": "refresh-1",
        "id_token": "id-1",
        "token_type": "Bearer",
        "expires_in": 3600,
        "scope": "chatgpt.tokens.use.direct email offline_access openid profile resource.invoke",
        "earliest_refresh_at": 1790034000
    })
}

#[tokio::test]
async fn code_exchange_posts_the_documented_form() {
    let server = MockHttpServer::start(vec![MockResponse::json(200, token_body())]);
    let auth = ChatGptAuth::with_base_urls(server.base_url(), "http://unused");

    let tokens = auth
        .exchange_code(
            "oaiapp_1",
            "the-code",
            "the-verifier",
            "http://127.0.0.1:1455/auth/callback",
        )
        .await
        .unwrap();

    assert_eq!(tokens.access_token, "access-1");
    assert_eq!(tokens.refresh_token.as_deref(), Some("refresh-1"));
    assert_eq!(tokens.id_token.as_deref(), Some("id-1"));
    assert_eq!(tokens.expires_in, Some(3600));
    assert!(
        tokens
            .scopes()
            .iter()
            .any(|s| s == "chatgpt.tokens.use.direct")
    );

    let requests = server.requests();
    assert_eq!(requests[0].method, "POST");
    assert_eq!(requests[0].path, "/api/accounts/oauth/token");
    assert_eq!(
        form(&requests[0]),
        pairs(&[
            ("grant_type", "authorization_code"),
            ("client_id", "oaiapp_1"),
            ("code", "the-code"),
            ("code_verifier", "the-verifier"),
            ("redirect_uri", "http://127.0.0.1:1455/auth/callback"),
            ("resource", "https://api.openai.com/v1"),
        ])
    );
}

#[tokio::test]
async fn refresh_posts_the_documented_form_without_scope() {
    let server = MockHttpServer::start(vec![MockResponse::json(200, token_body())]);
    let auth = ChatGptAuth::with_base_urls(server.base_url(), "http://unused");

    auth.refresh("oaiapp_1", "refresh-0").await.unwrap();

    let requests = server.requests();
    assert_eq!(requests[0].path, "/api/accounts/oauth/token");
    assert_eq!(
        form(&requests[0]),
        pairs(&[
            ("grant_type", "refresh_token"),
            ("client_id", "oaiapp_1"),
            ("refresh_token", "refresh-0"),
            ("resource", "https://api.openai.com/v1"),
        ])
    );
}

#[tokio::test]
async fn refresh_errors_say_whether_the_token_is_dead() {
    let server = MockHttpServer::start(vec![
        MockResponse::json(
            400,
            json!({ "error": "refresh_token_reused", "error_description": "already used" }),
        ),
        MockResponse::json(502, json!({ "detail": "bad gateway" })),
    ]);
    let auth = ChatGptAuth::with_base_urls(server.base_url(), "http://unused");

    let dead = auth.refresh("oaiapp_1", "refresh-0").await.unwrap_err();
    assert!(dead.is_unusable_refresh_token(), "{dead}");
    assert!(!dead.is_temporary());

    let outage = auth.refresh("oaiapp_1", "refresh-0").await.unwrap_err();
    assert!(!outage.is_unusable_refresh_token());
    assert!(outage.is_temporary(), "{outage}");
}

#[tokio::test]
async fn revocation_posts_the_refresh_token_and_accepts_an_empty_200() {
    let server = MockHttpServer::start(vec![
        MockResponse::bytes(200, "text/plain", Vec::new()),
        MockResponse::json(500, json!({})),
    ]);
    let auth = ChatGptAuth::with_base_urls(server.base_url(), "http://unused");

    auth.revoke("oaiapp_1", "refresh-1").await.unwrap();
    let failed = auth.revoke("oaiapp_1", "refresh-1").await.unwrap_err();
    assert!(failed.is_temporary());

    let requests = server.requests();
    assert_eq!(requests[0].path, "/api/accounts/oauth/revoke");
    assert_eq!(
        form(&requests[0]),
        pairs(&[
            ("token", "refresh-1"),
            ("token_type_hint", "refresh_token"),
            ("client_id", "oaiapp_1"),
        ])
    );
}

#[tokio::test]
async fn signing_keys_come_from_the_published_jwks() {
    let server = MockHttpServer::start(vec![MockResponse::json(
        200,
        json!({ "keys": [{ "kid": "k1", "kty": "RSA", "alg": "RS256", "use": "sig", "n": "AQAB", "e": "AQAB" }] }),
    )]);
    let auth = ChatGptAuth::with_base_urls(server.base_url(), "http://unused");

    let jwks = auth.jwks().await.unwrap();
    assert_eq!(jwks.keys[0].kid.as_deref(), Some("k1"));
    assert_eq!(server.requests()[0].path, "/.well-known/jwks.json");
}

#[tokio::test]
async fn model_list_keeps_listed_models_in_server_order() {
    let server = MockHttpServer::start(vec![MockResponse::json(
        200,
        json!({ "models": [
            { "slug": "gpt-6.3-astra", "display_name": "GPT-6.3 Astra", "visibility": "list" },
            { "slug": "internal-thing", "display_name": "Hidden", "visibility": "hide" },
            { "slug": "gpt-6.1-sol", "visibility": "list" },
            { "display_name": "No slug", "visibility": "list" }
        ] }),
    )]);
    let auth = ChatGptAuth::with_base_urls("http://unused", server.base_url());

    let models = auth.list_models("access-1").await.unwrap();

    assert_eq!(
        models,
        vec![
            PlanModel {
                slug: "gpt-6.3-astra".into(),
                display_name: "GPT-6.3 Astra".into(),
            },
            PlanModel {
                slug: "gpt-6.1-sol".into(),
                display_name: "gpt-6.1-sol".into(),
            },
        ]
    );
    let requests = server.requests();
    assert_eq!(requests[0].method, "GET");
    assert_eq!(requests[0].path, "/models");
    assert_eq!(requests[0].header("authorization"), Some("Bearer access-1"));
}

#[tokio::test]
async fn model_list_errors_keep_the_plan_error_code() {
    let server = MockHttpServer::start(vec![MockResponse::json(
        403,
        json!({ "error": { "code": "subscription_sharing_user_not_eligible", "message": "not eligible" } }),
    )]);
    let auth = ChatGptAuth::with_base_urls("http://unused", server.base_url());

    match auth.list_models("access-1").await.unwrap_err() {
        ChatGptError::Http { status, code, .. } => {
            assert_eq!(status, 403);
            assert_eq!(
                code.as_deref(),
                Some("subscription_sharing_user_not_eligible")
            );
        }
        other => panic!("unexpected {other:?}"),
    }
}
