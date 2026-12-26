use std::time::Duration;

use serde_json::{Value, json};
use tellm_core::{ChatRequest, ContentPart, Provider, ProviderError, ThinkingLevel, shared};
use tellm_gemini::{Gemini, INCOMPLETE_BEFORE_TEXT, INCOMPLETE_NOTE};
use tellm_test_support::{MockHttpServer as MockGemini, MockResponse};
use tokio::time::timeout;

fn request() -> ChatRequest {
    ChatRequest {
        model: "gemini-3.6-flash".to_string(),
        system: Some("Be concise.".to_string()),
        history: shared(vec![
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
        ]),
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
        max_requests: None,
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
        "gemini-nano-banana-3",
        "Gemini-Nano-Banana-3",
        "gemini-nano-banana-2.1",
        "Gemini-Nano-Banana-2.1",
        "gemini-3.1-flash-image",
        "gemini-3.1-flash-lite-image",
        "gemini-3-pro-image",
    ] {
        assert!(tellm_gemini::is_image_generation_model(model), "{model}");
    }
    for model in [
        "gemini-4-hydrogen",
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
    req.model = "gemini-nano-banana-3".to_string();

    let response = client(&mock).chat(&req).await.unwrap();

    assert_eq!(response.images.len(), 1);
    assert_eq!(response.images[0].media_type, "image/jpeg");
    let body = mock.requests()[0].json_body();
    assert_eq!(body["model"], "gemini-nano-banana-3");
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

fn file(media_type: &str, name: &str) -> ContentPart {
    ContentPart::Document {
        media_type: media_type.to_string(),
        base64: "QUJD".to_string(),
        name: Some(name.to_string()),
    }
}

#[tokio::test]
async fn office_files_go_as_documents_of_their_own_type() {
    for media_type in [
        "application/pdf",
        "application/msword",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.template",
        "application/vnd.oasis.opendocument.text",
        "application/vnd.ms-excel",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/vnd.oasis.opendocument.spreadsheet",
        "application/vnd.ms-powerpoint",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "application/vnd.oasis.opendocument.presentation",
    ] {
        let mock = MockGemini::start(vec![MockResponse::json(
            200,
            json!({ "status": "completed", "steps": [] }),
        )]);
        let mut req = request();
        req.input = vec![file(media_type, "report")];

        client(&mock).chat(&req).await.unwrap();

        let body = mock.requests()[0].json_body();
        let last = body["input"].as_array().unwrap().last().unwrap();
        assert_eq!(
            last["content"],
            json!([{ "type": "document", "data": "QUJD", "mime_type": media_type }])
        );
    }
}

#[tokio::test]
async fn audio_and_video_go_as_their_own_blocks_under_geminis_names() {
    for (media_type, block, gemini_type) in [
        ("audio/ogg", "audio", "audio/ogg"),
        ("audio/mpeg", "audio", "audio/mpeg"),
        ("audio/mp4", "audio", "audio/m4a"),
        ("audio/wav", "audio", "audio/wav"),
        ("audio/flac", "audio", "audio/flac"),
        ("audio/aac", "audio", "audio/aac"),
        ("audio/aiff", "audio", "audio/aiff"),
        ("audio/webm", "audio", "audio/webm"),
        ("video/mp4", "video", "video/mp4"),
        ("video/quicktime", "video", "video/mov"),
        ("video/x-msvideo", "video", "video/avi"),
        ("video/x-ms-wmv", "video", "video/wmv"),
        ("video/mpeg", "video", "video/mpeg"),
        ("video/webm", "video", "video/webm"),
        ("video/x-flv", "video", "video/x-flv"),
        ("video/3gpp", "video", "video/3gpp"),
    ] {
        let mock = MockGemini::start(vec![MockResponse::json(
            200,
            json!({ "status": "completed", "steps": [] }),
        )]);
        let mut req = request();
        req.input = vec![file(media_type, "recording")];

        client(&mock).chat(&req).await.unwrap();

        let body = mock.requests()[0].json_body();
        let last = body["input"].as_array().unwrap().last().unwrap();
        assert_eq!(
            last["content"],
            json!([{ "type": block, "data": "QUJD", "mime_type": gemini_type }])
        );
    }
}

#[tokio::test]
async fn a_file_gemini_cannot_read_is_refused_before_sending() {
    for (media_type, name) in [
        ("video/x-matroska", "film.mkv"),
        ("audio/amr", "call.amr"),
        ("application/rtf", "letter.rtf"),
        ("application/vnd.apple.pages", "plan.pages"),
        ("application/zip", "photos.zip"),
    ] {
        let mock = MockGemini::start(Vec::new());
        let mut req = request();
        req.input.push(file(media_type, name));

        let error = client(&mock).chat(&req).await.unwrap_err();

        assert!(
            matches!(&error, ProviderError::Unsupported(message) if *message
                == format!("Gemini Interactions does not support {media_type} files ({name})")),
            "{error:?}"
        );
        assert!(mock.requests().is_empty(), "{name}");
    }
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
        matches!(error.cause(), ProviderError::Unsupported(message) if message.contains("requires_action"))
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

#[tokio::test]
async fn completed_reply_replays_verbatim_steps_into_the_next_request() {
    let first_steps = json!([
        {
            "type": "thought",
            "signature": "sig-turn-1",
            "summary": []
        },
        {
            "type": "google_search_call",
            "call_id": "search-1",
            "arguments": {
                "queries": ["rust release"],
                "signature": "sig-call-1"
            }
        },
        {
            "type": "google_search_result",
            "call_id": "search-1",
            "result": {
                "search_suggestions": "latest rust",
                "signature": "sig-result-1"
            }
        },
        {
            "type": "model_output",
            "content": [
                {
                    "type": "text",
                    "text": "Completed answer.",
                    "annotations": [
                        {
                            "type": "url_citation",
                            "url": "https://example.com/rust",
                            "title": "Rust"
                        }
                    ]
                }
            ]
        }
    ]);
    let mock = MockGemini::start(vec![
        MockResponse::json(
            200,
            json!({
                "id": "interaction-completed-1",
                "model": "gemini-4-carbon",
                "status": "completed",
                "steps": first_steps,
                "usage": {
                    "total_input_tokens": 80,
                    "total_cached_tokens": 20,
                    "total_output_tokens": 15,
                    "total_thought_tokens": 10,
                    "grounding_tool_count": [{ "type": "google_search", "count": 1 }]
                }
            }),
        ),
        MockResponse::json(
            200,
            json!({
                "id": "interaction-completed-2",
                "model": "gemini-4-carbon",
                "status": "completed",
                "steps": [{
                    "type": "model_output",
                    "content": [{ "type": "text", "text": "Follow-up answer." }]
                }]
            }),
        ),
    ]);

    let first_req = ChatRequest {
        model: "gemini-4-carbon".to_string(),
        system: Some("Be concise.".to_string()),
        input: vec![ContentPart::Text {
            text: "First question.".to_string(),
        }],
        thinking: ThinkingLevel::Medium,
        web_search: true,
        ..ChatRequest::default()
    };
    let first_res = client(&mock).chat(&first_req).await.unwrap();
    assert_eq!(first_res.text, "Completed answer.");
    assert!(!first_res.incomplete);
    let usage = first_res.usage.unwrap();
    assert_eq!(usage.input_tokens, 60);
    assert_eq!(usage.cached_input_tokens, 20);
    assert_eq!(usage.output_tokens, 25);
    assert_eq!(usage.reasoning_tokens, 10);
    assert_eq!(usage.web_searches, 1);

    let second_req = ChatRequest {
        history: shared(first_res.turn_items.clone()),
        input: vec![ContentPart::Text {
            text: "Second question.".to_string(),
        }],
        ..first_req
    };
    let second_res = client(&mock).chat(&second_req).await.unwrap();
    assert_eq!(second_res.text, "Follow-up answer.");

    let second_body = mock.requests()[1].json_body();
    let expected_input = json!([
        {
            "type": "user_input",
            "content": [{ "type": "text", "text": "First question." }]
        },
        first_steps[0],
        first_steps[1],
        first_steps[2],
        first_steps[3],
        {
            "type": "user_input",
            "content": [{ "type": "text", "text": "Second question." }]
        }
    ]);
    assert_eq!(second_body["input"], expected_input);
}

#[tokio::test]
async fn incomplete_reply_with_partial_text_preserves_output_usage_and_clean_replay() {
    let partial_steps = json!([
        {
            "type": "thought",
            "signature": "sig-partial-thought",
            "summary": []
        },
        {
            "type": "google_search_call",
            "call_id": "search-partial",
            "arguments": {
                "queries": ["long topic"],
                "signature": "sig-partial-call"
            }
        },
        {
            "type": "google_search_result",
            "call_id": "search-partial",
            "result": {
                "search_suggestions": "topic",
                "signature": "sig-partial-result"
            }
        },
        {
            "type": "model_output",
            "content": [
                { "type": "text", "text": "The first half of the answer" }
            ]
        }
    ]);
    let mock = MockGemini::start(vec![
        MockResponse::json(
            200,
            json!({
                "id": "interaction-incomplete-1",
                "model": "gemini-4-carbon",
                "status": "incomplete",
                "steps": partial_steps,
                "usage": {
                    "total_input_tokens": 120,
                    "total_cached_tokens": 30,
                    "total_output_tokens": 40,
                    "total_thought_tokens": 15,
                    "grounding_tool_count": [{ "type": "google_search", "count": 2 }]
                }
            }),
        ),
        MockResponse::json(
            200,
            json!({
                "id": "interaction-completed-2",
                "model": "gemini-4-carbon",
                "status": "completed",
                "steps": [{
                    "type": "model_output",
                    "content": [{ "type": "text", "text": "And the rest." }]
                }]
            }),
        ),
    ]);

    let first_req = ChatRequest {
        model: "gemini-4-carbon".to_string(),
        input: vec![ContentPart::Text {
            text: "Explain everything.".to_string(),
        }],
        web_search: true,
        ..ChatRequest::default()
    };
    let first_res = client(&mock).chat(&first_req).await.unwrap();

    assert!(first_res.incomplete);
    assert_eq!(
        first_res.text,
        format!("The first half of the answer{INCOMPLETE_NOTE}")
    );
    let usage = first_res.usage.unwrap();
    assert_eq!(usage.input_tokens, 90);
    assert_eq!(usage.cached_input_tokens, 30);
    assert_eq!(usage.output_tokens, 55);
    assert_eq!(usage.reasoning_tokens, 15);
    assert_eq!(usage.web_searches, 2);
    assert_eq!(
        first_res.turn_items[1..],
        partial_steps.as_array().unwrap()[..],
        "stored steps must keep the provider's raw steps without any local cutoff notice"
    );

    let second_req = ChatRequest {
        history: shared(first_res.turn_items.clone()),
        input: vec![ContentPart::Text {
            text: "Please continue.".to_string(),
        }],
        ..first_req
    };
    let second_res = client(&mock).chat(&second_req).await.unwrap();
    assert_eq!(second_res.text, "And the rest.");

    let second_body = mock.requests()[1].json_body();
    assert!(
        !second_body.to_string().contains("Reply cut off"),
        "local cutoff notice must never reach the next provider request: {second_body}"
    );
    let expected_input = json!([
        {
            "type": "user_input",
            "content": [{ "type": "text", "text": "Explain everything." }]
        },
        partial_steps[0],
        partial_steps[1],
        partial_steps[2],
        partial_steps[3],
        {
            "type": "user_input",
            "content": [{ "type": "text", "text": "Please continue." }]
        }
    ]);
    assert_eq!(second_body["input"], expected_input);
}

#[tokio::test]
async fn incomplete_reply_with_partial_image_preserves_image_usage_and_clean_replay() {
    let partial_steps = json!([
        {
            "type": "model_output",
            "content": [
                { "type": "image", "mime_type": "image/png", "data": "PARTIALPNG" }
            ]
        }
    ]);
    let mock = MockGemini::start(vec![
        MockResponse::json(
            200,
            json!({
                "status": "incomplete",
                "steps": partial_steps,
                "usage": {
                    "total_input_tokens": 50,
                    "total_output_tokens": 20
                }
            }),
        ),
        MockResponse::json(
            200,
            json!({
                "status": "completed",
                "steps": [{
                    "type": "model_output",
                    "content": [{ "type": "text", "text": "Done." }]
                }]
            }),
        ),
    ]);

    let mut first_req = ChatRequest {
        model: "gemini-nano-banana-2.1".to_string(),
        input: vec![ContentPart::Text {
            text: "Draw a lighthouse.".to_string(),
        }],
        image_generation: true,
        ..ChatRequest::default()
    };
    let first_res = client(&mock).chat(&first_req).await.unwrap();

    assert!(first_res.incomplete);
    assert_eq!(first_res.text, INCOMPLETE_NOTE.trim_start());
    assert_eq!(first_res.images.len(), 1);
    assert_eq!(first_res.images[0].media_type, "image/png");
    assert_eq!(first_res.images[0].base64, "PARTIALPNG");
    assert_eq!(first_res.usage.unwrap().output_tokens, 20);

    first_req.history = shared(first_res.turn_items.clone());
    first_req.image_generation = false;
    first_req.input = vec![ContentPart::Text {
        text: "Describe it.".to_string(),
    }];
    client(&mock).chat(&first_req).await.unwrap();

    let second_body = mock.requests()[1].json_body();
    assert!(
        !second_body.to_string().contains("Reply cut off"),
        "local cutoff notice must never enter replayed history: {second_body}"
    );
    assert_eq!(
        second_body["input"],
        json!([
            {
                "type": "user_input",
                "content": [{ "type": "text", "text": "Draw a lighthouse." }]
            },
            partial_steps[0],
            {
                "type": "user_input",
                "content": [{ "type": "text", "text": "Describe it." }]
            }
        ])
    );
}

#[tokio::test]
async fn incomplete_reply_without_usable_content_is_an_api_error() {
    let cases = [
        (
            "empty steps",
            json!({ "status": "incomplete", "steps": [] }),
            INCOMPLETE_BEFORE_TEXT,
        ),
        (
            "thought-only steps",
            json!({
                "status": "incomplete",
                "steps": [{ "type": "thought", "signature": "sig-only", "summary": [] }]
            }),
            INCOMPLETE_BEFORE_TEXT,
        ),
        (
            "whitespace-only text with error detail",
            json!({
                "status": "incomplete",
                "steps": [{
                    "type": "model_output",
                    "content": [{ "type": "text", "text": "  \n\t " }]
                }],
                "errors": [{
                    "code": "max_tokens",
                    "message": "Output token limit reached."
                }]
            }),
            "Output token limit reached.",
        ),
        (
            "reported usage",
            json!({
                "status": "incomplete",
                "steps": [],
                "usage": { "total_input_tokens": 7, "total_thought_tokens": 65536 }
            }),
            INCOMPLETE_BEFORE_TEXT,
        ),
    ];

    for (label, payload, expected_substring) in cases {
        let mock = MockGemini::start(vec![MockResponse::json(200, payload)]);
        let error = client(&mock).chat(&request()).await.unwrap_err();
        assert!(
            matches!(error.cause(), ProviderError::Api { status: 200, message } if message.contains(expected_substring)),
            "{label}: expected Api 200 containing {expected_substring:?}, got {error:?}"
        );
        let ProviderError::AfterAnswers { usages, .. } = &error else {
            panic!("{label}: the model ran: {error:?}");
        };
        let output = usages[0].map(|usage| usage.output_tokens);
        assert_eq!(output, (label == "reported usage").then_some(65_536));
    }
}

#[tokio::test]
async fn failed_interaction_reports_api_error_or_safety_refusal() {
    let failed_with_error = MockGemini::start(vec![MockResponse::json(
        200,
        json!({
            "status": "failed",
            "errors": [{
                "code": "internal_error",
                "message": "Backend execution failed."
            }],
            "steps": [{
                "type": "model_output",
                "content": [{ "type": "text", "text": "Should not be returned." }]
            }]
        }),
    )]);
    let err = client(&failed_with_error)
        .chat(&request())
        .await
        .unwrap_err();
    assert!(
        matches!(err.cause(), ProviderError::Api { status: 200, message }
            if message.contains("failed") && message.contains("Backend execution failed.")),
        "{err:?}"
    );

    let failed_without_error = MockGemini::start(vec![MockResponse::json(
        200,
        json!({ "status": "failed", "steps": [] }),
    )]);
    let err = client(&failed_without_error)
        .chat(&request())
        .await
        .unwrap_err();
    assert!(
        matches!(err.cause(), ProviderError::Api { status: 200, message } if message.contains("failed")),
        "{err:?}"
    );

    for (label, status, code) in [
        ("failed safety error", "failed", "safety"),
        (
            "failed URI safety error",
            "failed",
            "https://generativelanguage.googleapis.com/errors/prohibited_content",
        ),
        ("incomplete safety error", "incomplete", "safety"),
    ] {
        let mock = MockGemini::start(vec![MockResponse::json(
            200,
            json!({
                "status": status,
                "errors": [{
                    "code": code,
                    "message": "Response blocked by safety filter."
                }],
                "steps": [{
                    "type": "model_output",
                    "content": [{ "type": "text", "text": "Unsafe partial text." }]
                }]
            }),
        )]);
        let err = client(&mock).chat(&request()).await.unwrap_err();
        assert!(
            matches!(err.cause(), ProviderError::Refusal(message) if message == "Response blocked by safety filter."),
            "{label}: expected Refusal, got {err:?}"
        );
    }
}

#[tokio::test]
async fn cancelled_interaction_reports_api_error_not_unsupported() {
    let mock = MockGemini::start(vec![MockResponse::json(
        200,
        json!({
            "status": "cancelled",
            "steps": [{
                "type": "model_output",
                "content": [{ "type": "text", "text": "Partial text from cancelled run." }]
            }]
        }),
    )]);

    let error = client(&mock).chat(&request()).await.unwrap_err();

    assert!(
        matches!(error.cause(), ProviderError::Api { status: 200, message } if message.contains("cancelled")),
        "{error:?}"
    );
}

#[tokio::test]
async fn unsupported_follow_up_statuses_report_unsupported() {
    let cases = [
        json!({ "status": "in_progress", "steps": [] }),
        json!({ "status": "requires_action", "steps": [] }),
        json!({
            "status": "requires_continuation",
            "continuation_token": "tok-123",
            "steps": [{
                "type": "model_output",
                "content": [{ "type": "text", "text": "Needs continuation." }]
            }]
        }),
        json!({ "status": "queued", "steps": [] }),
        json!({ "status": "awaiting_approval", "steps": [] }),
    ];

    for payload in cases {
        let expected_status = payload["status"].as_str().unwrap().to_string();
        let mock = MockGemini::start(vec![MockResponse::json(200, payload)]);
        let error = client(&mock).chat(&request()).await.unwrap_err();
        assert!(
            matches!(error.cause(), ProviderError::Unsupported(message) if message.contains(&expected_status)),
            "status {expected_status}: expected Unsupported, got {error:?}"
        );
    }
}

#[tokio::test]
async fn documented_http_safety_blocks_become_refusals() {
    let cases = [
        (
            "interactions safety code",
            json!({
                "error": {
                    "code": "safety",
                    "message": "Input blocked: safety"
                }
            }),
            "Input blocked: safety",
        ),
        (
            "interactions jailbreak code",
            json!({
                "error": {
                    "code": "jailbreak",
                    "message": "Input blocked: jailbreak"
                }
            }),
            "Input blocked: jailbreak",
        ),
        (
            "interactions prohibited_content code",
            json!({
                "error": {
                    "code": "prohibited_content",
                    "message": "Input blocked: prohibited_content"
                }
            }),
            "Input blocked: prohibited_content",
        ),
        (
            "interactions blocklist code",
            json!({
                "error": {
                    "code": "blocklist",
                    "message": "Input blocked: blocklist"
                }
            }),
            "Input blocked: blocklist",
        ),
        (
            "interactions recitation code",
            json!({
                "error": {
                    "code": "recitation",
                    "message": "Response blocked due to recitation."
                }
            }),
            "Response blocked due to recitation.",
        ),
        (
            "interactions spii code",
            json!({
                "error": {
                    "code": "spii",
                    "message": "Response blocked due to SPII."
                }
            }),
            "Response blocked due to SPII.",
        ),
        (
            "interactions image_safety code without message",
            json!({
                "error": {
                    "code": "image_safety"
                }
            }),
            "image_safety",
        ),
        (
            "google rpc ErrorInfo PROHIBITED_CONTENT",
            json!({
                "error": {
                    "code": 400,
                    "status": "INVALID_ARGUMENT",
                    "message": "Request blocked by policy.",
                    "details": [{
                        "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                        "reason": "PROHIBITED_CONTENT",
                        "domain": "googleapis.com"
                    }]
                }
            }),
            "Request blocked by policy.",
        ),
        (
            "google rpc 400 with documented Input blocked prefix",
            json!({
                "error": {
                    "code": 400,
                    "status": "INVALID_ARGUMENT",
                    "message": "Input blocked: safety"
                }
            }),
            "Input blocked: safety",
        ),
    ];

    for (label, payload, expected_substring) in cases {
        let mock = MockGemini::start(vec![MockResponse::json(400, payload)]);
        let error = client(&mock).chat(&request()).await.unwrap_err();
        assert!(
            matches!(&error, ProviderError::Refusal(message) if message.contains(expected_substring)),
            "{label}: expected Refusal containing {expected_substring:?}, got {error:?}"
        );
    }
}

#[tokio::test]
async fn arbitrary_http_400_errors_stay_api_errors() {
    let cases = [
        (
            "invalid_request bad thinking level",
            400,
            json!({
                "error": {
                    "code": "invalid_request",
                    "message": "The value 'minimal' is not supported for 'thinking_level'."
                }
            }),
        ),
        (
            "invalid_request mentioning safety_settings",
            400,
            json!({
                "error": {
                    "code": "invalid_request",
                    "message": "Unknown field 'safety_settings' in request."
                }
            }),
        ),
        (
            "failed_precondition",
            400,
            json!({
                "error": {
                    "code": "failed_precondition",
                    "message": "Billing is not enabled for this project."
                }
            }),
        ),
        (
            "malformed_function_call",
            400,
            json!({
                "error": {
                    "code": "malformed_function_call",
                    "message": "The model generated a malformed call."
                }
            }),
        ),
        (
            "rpc INVALID_ARGUMENT mentioning safety",
            400,
            json!({
                "error": {
                    "code": 400,
                    "status": "INVALID_ARGUMENT",
                    "message": "Invalid value at 'safety_settings[0].threshold'"
                }
            }),
        ),
        (
            "rpc INVALID_ARGUMENT without documented Input blocked prefix",
            400,
            json!({
                "error": {
                    "code": 400,
                    "status": "INVALID_ARGUMENT",
                    "message": "Input blocked by custom schema validator"
                }
            }),
        ),
        (
            "non-400 server error carrying safety code stays Api",
            500,
            json!({
                "error": {
                    "code": "safety",
                    "message": "Internal safety service error."
                }
            }),
        ),
    ];

    for (label, status, payload) in cases {
        let mock = MockGemini::start(vec![MockResponse::json(status, payload)]);
        let error = client(&mock).chat(&request()).await.unwrap_err();
        assert!(
            matches!(&error, ProviderError::Api { status: actual, .. } if *actual == status),
            "{label}: expected Api {status}, got {error:?}"
        );
    }
}

#[tokio::test]
async fn extra_request_fields_deep_merge_generation_config_on_gemini() {
    let ok = || {
        MockResponse::json(
            200,
            json!({
                "status": "completed",
                "steps": [{ "type": "model_output", "content": [{ "type": "text", "text": "ok" }] }]
            }),
        )
    };
    let mock = MockGemini::start(vec![ok(), ok()]);
    let extra: serde_json::Map<String, Value> = serde_json::from_value(json!({
        "store": true,
        "safety_settings": [{ "type": "hate_speech", "threshold": "block_only_high" }],
        "generation_config": {
            "thinking_level": "low",
            "max_output_tokens": 8192,
            "seed": 7
        }
    }))
    .unwrap();

    // High thinking: preserves tellm's thinking_level and merges extra subkeys.
    client(&mock)
        .with_request_fields(extra.clone())
        .chat(&request())
        .await
        .unwrap();
    let high_body = mock.requests()[0].json_body();
    assert_eq!(high_body["store"], false);
    assert_eq!(
        high_body["safety_settings"],
        json!([{ "type": "hate_speech", "threshold": "block_only_high" }])
    );
    assert_eq!(
        high_body["generation_config"],
        json!({
            "thinking_level": "high",
            "max_output_tokens": 8192,
            "seed": 7
        })
    );

    // Off thinking (no off_effort): inserts generation_config from extra cleanly.
    let mut off_req = request();
    off_req.thinking = ThinkingLevel::Off;
    let off_extra: serde_json::Map<String, Value> = serde_json::from_value(json!({
        "generation_config": { "max_output_tokens": 4096 }
    }))
    .unwrap();
    client(&mock)
        .with_request_fields(off_extra)
        .chat(&off_req)
        .await
        .unwrap();
    let off_body = mock.requests()[1].json_body();
    assert_eq!(
        off_body["generation_config"],
        json!({ "max_output_tokens": 4096 })
    );
}
