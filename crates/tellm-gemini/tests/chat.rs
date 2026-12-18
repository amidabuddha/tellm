use std::time::Duration;

use serde_json::{Value, json};
use tellm_core::{ChatRequest, ContentPart, Provider, ProviderError, ThinkingLevel};
use tellm_gemini::Gemini;
use tellm_test_support::{MockHttpServer as MockGemini, MockResponse};
use tokio::time::timeout;

fn request() -> ChatRequest {
    ChatRequest {
        model: "gemini-3.6-flash".to_string(),
        system: Some("Be concise.".to_string()),
        history: vec![
            json!({
                "type": "user_input",
                "content": [{ "type": "text", "text": "Earlier question" }]
            }),
            json!({
                "type": "thought",
                "signature": "opaque-previous-thought"
            }),
            json!({
                "type": "google_search_result",
                "call_id": "search-1",
                "result": {
                    "search_suggestions": "previous",
                    "signature": "opaque-search-result"
                }
            }),
            json!({
                "type": "model_output",
                "content": [{ "type": "text", "text": "Earlier answer" }]
            }),
        ],
        input: vec![
            ContentPart::Image {
                media_type: "image/png".to_string(),
                base64: "iVBORw0KGgo=".to_string(),
            },
            ContentPart::Document {
                media_type: "application/pdf".to_string(),
                base64: "JVBERi0x".to_string(),
                name: Some("paper.pdf".to_string()),
            },
            ContentPart::Text {
                text: "Answer with search.".to_string(),
            },
        ],
        thinking: ThinkingLevel::High,
        web_search: true,
        image_generation: false,
        research: false,
        research_results: Vec::new(),
        one_off: false,
    }
}

fn client(mock: &MockGemini) -> Gemini {
    Gemini::new("test-key", Some(mock.base_url().to_string()))
}

fn short_timeout_client(mock: &MockGemini) -> Gemini {
    Gemini::with_base_url_and_timeout(
        "test-key",
        Some(mock.base_url().to_string()),
        Duration::from_millis(50),
    )
}

#[tokio::test]
async fn chat_maps_request_and_preserves_steps_verbatim() {
    let steps = json!([
        {
            "type": "thought",
            "signature": "opaque-new-thought",
            "summary": []
        },
        {
            "type": "google_search_call",
            "call_id": "search-2",
            "arguments": {
                "queries": ["latest"],
                "signature": "opaque-search-call"
            }
        },
        {
            "type": "google_search_result",
            "call_id": "search-2",
            "result": {
                "search_suggestions": "suggestion",
                "signature": "opaque-search-result-new"
            }
        },
        {
            "type": "model_output",
            "content": [
                { "type": "text", "text": "First " },
                { "type": "text", "text": "second." }
            ]
        }
    ]);
    let mock = MockGemini::start(vec![MockResponse::json(
        200,
        json!({
            "id": "interaction-1",
            "model": "gemini-3.6-flash",
            "status": "completed",
            "steps": steps
        }),
    )]);

    let response = client(&mock).chat(&request()).await.unwrap();

    assert_eq!(response.text, "First second.");
    assert!(response.images.is_empty());
    assert_eq!(response.turn_items.len(), 5);
    assert_eq!(response.turn_items[0]["type"], "user_input");
    assert_eq!(response.turn_items[1..], steps.as_array().unwrap()[..]);

    let requests = mock.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].method, "POST");
    assert_eq!(requests[0].path, "/v1/interactions");
    assert_eq!(requests[0].header("x-goog-api-key"), Some("test-key"));

    let body = requests[0].json_body();
    assert_eq!(body["model"], "gemini-3.6-flash");
    assert_eq!(body["system_instruction"], "Be concise.");
    assert_eq!(body["store"], false);
    assert_eq!(body["stream"], false);
    assert_eq!(
        body["generation_config"],
        json!({ "thinking_level": "high" })
    );
    assert_eq!(
        body["tools"],
        json!([
            { "type": "google_search", "search_types": ["web_search"] }
        ])
    );

    let input = body["input"].as_array().unwrap();
    assert_eq!(input.len(), 5);
    assert_eq!(
        input[1]["signature"], "opaque-previous-thought",
        "history thought signatures must be sent back verbatim"
    );
    assert_eq!(
        input[2]["result"]["signature"], "opaque-search-result",
        "search result signatures must be sent back verbatim"
    );
    assert_eq!(
        input[4],
        json!({
            "type": "user_input",
            "content": [
                {
                    "type": "image",
                    "data": "iVBORw0KGgo=",
                    "mime_type": "image/png"
                },
                {
                    "type": "document",
                    "data": "JVBERi0x",
                    "mime_type": "application/pdf"
                },
                {
                    "type": "text",
                    "text": "Answer with search."
                }
            ]
        })
    );
}

#[tokio::test]
async fn off_reasoning_and_no_options_omit_optional_fields() {
    let mock = MockGemini::start(vec![MockResponse::json(
        200,
        json!({
            "status": "completed",
            "steps": [
                {
                    "type": "model_output",
                    "content": [{ "type": "text", "text": "ok" }]
                }
            ]
        }),
    )]);
    let mut req = request();
    req.system = None;
    req.history = Vec::new();
    req.input = vec![ContentPart::Text {
        text: "Hi".to_string(),
    }];
    req.thinking = ThinkingLevel::Off;
    req.web_search = false;
    req.image_generation = false;

    let response = client(&mock).chat(&req).await.unwrap();

    assert_eq!(response.text, "ok");
    let body = mock.requests()[0].json_body();
    assert_eq!(body["store"], false);
    assert_missing(&body, "system_instruction");
    assert_missing(&body, "generation_config");
    assert_missing(&body, "tools");
    assert_missing(&body, "response_format");
    assert_missing(&body, "cache_control");
}

#[tokio::test]
async fn image_generation_extracts_image_content() {
    let mock = MockGemini::start(vec![MockResponse::json(
        200,
        json!({
            "status": "completed",
            "steps": [
                {
                    "type": "model_output",
                    "content": [
                        { "type": "text", "text": "created" },
                        { "type": "image", "mime_type": "image/png", "data": "BASE64PNG" }
                    ]
                }
            ]
        }),
    )]);
    let mut req = request();
    req.image_generation = true;
    req.model = "gemini-3.1-flash-image".to_string();

    let response = client(&mock).chat(&req).await.unwrap();

    assert_eq!(response.text, "created");
    assert_eq!(response.images.len(), 1);
    assert_eq!(response.images[0].media_type, "image/png");
    assert_eq!(response.images[0].base64, "BASE64PNG");
    assert_eq!(
        mock.requests()[0].json_body()["response_format"],
        json!({ "type": "image" })
    );
}

#[test]
fn image_model_rule_covers_current_google_image_ids() {
    for model in [
        "gemini-nano-banana-2.1",
        "Gemini-Nano-Banana-2.1",
        "gemini-3.1-flash-image",
        "gemini-3.1-flash-lite-image",
        "gemini-3-pro-image",
    ] {
        assert!(tellm_gemini::is_image_generation_model(model), "{model}");
    }
    for model in [
        "gemini-4-carbon",
        "gemini-4-argon",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
    ] {
        assert!(!tellm_gemini::is_image_generation_model(model), "{model}");
    }
}

#[tokio::test]
async fn nano_banana_model_is_accepted_for_image_generation() {
    let mock = MockGemini::start(vec![MockResponse::json(
        200,
        json!({
            "status": "completed",
            "steps": [
                {
                    "type": "model_output",
                    "content": [
                        { "type": "image", "mime_type": "image/jpeg", "data": "BASE64JPEG" }
                    ]
                }
            ]
        }),
    )]);
    let mut req = request();
    req.image_generation = true;
    req.web_search = false;
    req.model = "gemini-nano-banana-2.1".to_string();

    let response = client(&mock).chat(&req).await.unwrap();

    assert_eq!(response.images.len(), 1);
    assert_eq!(response.images[0].media_type, "image/jpeg");
    let body = mock.requests()[0].json_body();
    assert_eq!(body["model"], "gemini-nano-banana-2.1");
    assert_eq!(body["response_format"], json!({ "type": "image" }));
}

#[tokio::test]
async fn image_generation_requires_image_model_before_network() {
    let mut req = request();
    req.image_generation = true;
    let error = Gemini::new("test-key", Some("http://127.0.0.1:9".to_string()))
        .chat(&req)
        .await
        .unwrap_err();

    assert!(
        error
            .to_string()
            .contains("requires an image-capable model"),
        "{error}"
    );
}

#[tokio::test]
async fn unsupported_document_type_is_reported_before_network() {
    let mut req = request();
    req.input = vec![ContentPart::Document {
        media_type: "application/msword".to_string(),
        base64: "DOC".to_string(),
        name: Some("doc.doc".to_string()),
    }];

    let error = Gemini::new("test-key", Some("http://127.0.0.1:9".to_string()))
        .chat(&req)
        .await
        .unwrap_err();

    assert!(
        matches!(error, ProviderError::Unsupported(message) if message.contains("application/msword"))
    );
}

#[tokio::test]
async fn api_error_uses_gemini_error_message() {
    let mock = MockGemini::start(vec![MockResponse::json(
        400,
        json!({
            "error": {
                "code": 400,
                "message": "invalid thought signature",
                "status": "INVALID_ARGUMENT"
            }
        }),
    )]);

    let error = client(&mock).chat(&request()).await.unwrap_err();

    assert!(
        matches!(error, ProviderError::Api { status: 400, message } if message == "invalid thought signature")
    );
}

#[tokio::test]
async fn non_completed_status_is_reported_unsupported() {
    let mock = MockGemini::start(vec![MockResponse::json(
        200,
        json!({
            "status": "requires_action",
            "steps": []
        }),
    )]);

    let error = client(&mock).chat(&request()).await.unwrap_err();

    assert!(
        matches!(error, ProviderError::Unsupported(message) if message.contains("requires_action"))
    );
}

#[tokio::test]
async fn stalled_provider_request_times_out_instead_of_hanging() {
    let mock = MockGemini::start_stalled();

    let error = timeout(
        Duration::from_secs(2),
        short_timeout_client(&mock).chat(&request()),
    )
    .await
    .expect("client future should complete within test timeout")
    .unwrap_err();

    assert!(matches!(error, ProviderError::Http(_)), "{error}");
    assert_eq!(mock.requests()[0].path, "/v1/interactions");
}

#[tokio::test]
async fn max_reasoning_sends_high_unless_another_level_is_configured() {
    for (configured, expected) in [(None, "high"), (Some("medium"), "medium")] {
        let mock = MockGemini::start(vec![MockResponse::json(
            200,
            json!({
                "status": "completed",
                "steps": [
                    {
                        "type": "model_output",
                        "content": [{ "type": "text", "text": "ok" }]
                    }
                ]
            }),
        )]);
        let mut req = request();
        req.history = Vec::new();
        req.thinking = ThinkingLevel::Max;

        client(&mock)
            .with_max_effort(configured.map(str::to_string))
            .chat(&req)
            .await
            .unwrap();

        let body = mock.requests()[0].json_body();
        assert_eq!(
            body["generation_config"]["thinking_level"], expected,
            "configured max_effort: {configured:?}"
        );
    }
}

#[tokio::test]
async fn off_reasoning_sends_the_configured_off_effort() {
    let mock = MockGemini::start(vec![MockResponse::json(
        200,
        json!({
            "status": "completed",
            "steps": [
                {
                    "type": "model_output",
                    "content": [{ "type": "text", "text": "ok" }]
                }
            ]
        }),
    )]);
    let mut req = request();
    req.history = Vec::new();
    req.thinking = ThinkingLevel::Off;

    client(&mock)
        .with_off_effort(Some("low".to_string()))
        .with_max_effort(Some("high".to_string()))
        .chat(&req)
        .await
        .unwrap();

    let body = mock.requests()[0].json_body();
    assert_eq!(body["generation_config"]["thinking_level"], "low");
}

fn assert_missing(value: &Value, key: &str) {
    assert!(
        value.get(key).is_none(),
        "expected {key} to be absent from {value}"
    );
}

#[tokio::test]
async fn usage_bills_thoughts_as_output_and_counts_grounding_queries() {
    let mock = MockGemini::start(vec![MockResponse::json(
        200,
        json!({
            "status": "completed",
            "steps": [{
                "type": "model_output",
                "content": [{ "type": "text", "text": "Answer." }]
            }],
            "usage": {
                "input_tokens_by_modality": [{ "modality": "text", "tokens": 100 }],
                "total_cached_tokens": 40,
                "total_input_tokens": 100,
                "total_output_tokens": 25,
                "total_thought_tokens": 22,
                "total_tool_use_tokens": 50,
                "total_tokens": 147,
                "grounding_tool_count": [{ "type": "google_search", "count": 3 }]
            }
        }),
    )]);

    let response = client(&mock).chat(&request()).await.unwrap();

    let usage = response.usage.unwrap();
    assert_eq!(usage.input_tokens, 60);
    assert_eq!(usage.cached_input_tokens, 40);
    assert_eq!(usage.output_tokens, 47);
    assert_eq!(usage.reasoning_tokens, 22);
    assert_eq!(usage.web_searches, 3);
}

#[tokio::test]
async fn a_non_json_error_page_keeps_its_status() {
    let mock = MockGemini::start(vec![MockResponse::bytes(
        502,
        "text/html",
        "<html><head><title>502 Bad Gateway</title></head><body>nginx</body></html>",
    )]);

    let error = client(&mock).chat(&request()).await.unwrap_err();

    assert!(
        matches!(&error, ProviderError::Api { status: 502, message } if message == "502 Bad Gateway"),
        "{error:?}"
    );
}

#[tokio::test]
async fn research_as_a_room_model_is_reported_unsupported_before_network() {
    let mut req = request();
    req.research = true;

    let error = Gemini::new("test-key", Some("http://127.0.0.1:9".to_string()))
        .chat(&req)
        .await
        .unwrap_err();

    assert!(matches!(error, ProviderError::Unsupported(message) if message.contains("research")),);
}

#[test]
fn cited_sources_are_read_from_url_citations_once_each_in_order() {
    let steps = vec![
        json!({ "type": "user_input", "content": [{ "type": "text", "text": "rate?" }] }),
        json!({ "type": "google_search_call", "arguments": { "queries": ["EUR BGN rate"] } }),
        json!({
            "type": "model_output",
            "content": [
                {
                    "type": "text",
                    "text": "Fixed at 1.95583.",
                    "annotations": [
                        { "type": "url_citation", "url": "https://bnb.bg/r", "title": "BNB", "start_index": 0, "end_index": 8 },
                        { "type": "url_citation", "url": "https://ecb.europa.eu/r", "title": "ECB" },
                        { "type": "url_citation", "url": "https://bnb.bg/r", "title": "BNB again" },
                        { "type": "url_citation", "url": "" },
                        { "type": "file_citation", "url": "https://not-a-web-source" }
                    ]
                },
                { "type": "text", "text": "No annotations here." }
            ]
        }),
    ];

    let sources = tellm_gemini::cited_sources(&steps);

    let pairs: Vec<(&str, &str)> = sources
        .iter()
        .map(|source| (source.title.as_str(), source.url.as_str()))
        .collect();
    assert_eq!(
        pairs,
        vec![
            ("BNB", "https://bnb.bg/r"),
            ("ECB", "https://ecb.europa.eu/r")
        ]
    );
    assert!(tellm_gemini::cited_sources(&steps[..2]).is_empty());
}

#[tokio::test]
async fn a_one_off_request_without_search_writes_nothing_to_the_cache() {
    let reply = || {
        MockResponse::json(
            200,
            json!({
                "status": "completed",
                "steps": [{ "type": "model_output", "content": [{ "type": "text", "text": "ok" }] }]
            }),
        )
    };
    let mock = MockGemini::start(vec![reply(), reply(), reply()]);
    let question = |one_off, web_search| ChatRequest {
        model: "gemini-4-neon".to_string(),
        system: Some("Be concise.".to_string()),
        input: vec![ContentPart::Text {
            text: "A long pasted text.".to_string(),
        }],
        web_search,
        one_off,
        ..ChatRequest::default()
    };

    // A message-mode turn; one that searches; a chat's first turn.
    for request in [
        question(true, false),
        question(true, true),
        question(false, false),
    ] {
        client(&mock).chat(&request).await.unwrap();
    }

    let bodies: Vec<Value> = mock
        .requests()
        .iter()
        .map(|request| request.json_body())
        .collect();
    assert_eq!(bodies[0]["cache_control"], json!({ "mode": "off" }));
    for body in &bodies[1..] {
        assert_missing(body, "cache_control");
    }
}
