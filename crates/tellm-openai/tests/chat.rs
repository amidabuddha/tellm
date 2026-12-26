use std::time::Duration;

use serde_json::{Value, json};
use tellm_core::research::{self, ResearchCall, ResearchResult};
use tellm_core::{
    CUT_OFF_NOTE, ChatRequest, ContentPart, OUTPUT_LIMIT_BEFORE_TEXT, Provider, ProviderError,
    ThinkingLevel, shared,
};
use tellm_openai::{
    CONTENT_FILTER_REFUSAL, INCOMPLETE_NOTE, Responses, cited_sources, research_as_text,
};
use tellm_test_support::{MockHttpServer as MockOpenAi, MockResponse};
use tokio::time::timeout;

fn request() -> ChatRequest {
    ChatRequest {
        model: "gpt-5.5".to_string(),
        system: Some("Be concise.".to_string()),
        history: shared(vec![
            json!({
                "role": "user",
                "content": [{ "type": "input_text", "text": "Earlier question" }]
            }),
            json!({
                "type": "reasoning",
                "id": "rs_prev",
                "encrypted_content": "previous-opaque-reasoning"
            }),
            json!({
                "type": "function_call",
                "id": "fc_prev",
                "call_id": "call_prev",
                "name": "lookup",
                "arguments": "{\"q\":\"earlier\"}"
            }),
            json!({
                "type": "message",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": "Earlier answer" }]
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
                text: "Answer with an image.".to_string(),
            },
        ],
        thinking: ThinkingLevel::High,
        web_search: true,
        image_generation: true,
        research: false,
        research_results: Vec::new(),
        one_off: false,
        max_requests: None,
    }
}

fn client(mock: &MockOpenAi) -> Responses {
    Responses::new("test-key", Some(mock.base_url().to_string()))
}

fn short_timeout_client(mock: &MockOpenAi) -> Responses {
    Responses::with_base_url_and_timeout(
        "test-key",
        Some(mock.base_url().to_string()),
        Duration::from_millis(50),
    )
}

#[tokio::test]
async fn chat_maps_request_and_preserves_output_items_verbatim() {
    let output = json!([
        {
            "type": "reasoning",
            "id": "rs_1",
            "encrypted_content": "new-opaque-reasoning",
            "summary": []
        },
        {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "lookup",
            "arguments": "{\"q\":\"latest\"}"
        },
        {
            "type": "message",
            "role": "assistant",
            "content": [
                { "type": "output_text", "text": "First " },
                { "type": "output_text", "text": "second." }
            ]
        },
        {
            "type": "image_generation_call",
            "id": "ig_1",
            "result": "BASE64PNG"
        }
    ]);
    let mock = MockOpenAi::start(vec![MockResponse::json(
        200,
        json!({
            "id": "resp_1",
            "object": "response",
            "output": output
        }),
    )]);

    let response = client(&mock).chat(&request()).await.unwrap();

    assert_eq!(response.text, "First second.");
    assert_eq!(response.images.len(), 1);
    assert_eq!(response.images[0].media_type, "image/png");
    assert_eq!(response.images[0].base64, "BASE64PNG");
    assert_eq!(response.turn_items.len(), 5);
    assert_eq!(response.turn_items[0]["role"], "user");
    assert_eq!(response.turn_items[0]["content"][0]["type"], "input_image");
    assert_eq!(response.turn_items[0]["content"][1]["type"], "input_file");
    assert_eq!(response.turn_items[1..], output.as_array().unwrap()[..]);

    let requests = mock.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].method, "POST");
    assert_eq!(requests[0].path, "/responses");
    assert_eq!(requests[0].header("authorization"), Some("Bearer test-key"));

    let body = requests[0].json_body();
    assert_eq!(body["model"], "gpt-5.5");
    assert_missing(&body, "instructions");
    assert_eq!(body["store"], false);
    assert_missing(&body, "max_output_tokens");
    assert_eq!(body["reasoning"], json!({ "effort": "high" }));
    // OpenAI returns encrypted reasoning by default; the flag is legacy.
    assert_missing(&body, "include");
    assert_eq!(
        body["tools"],
        json!([
            { "type": "web_search" },
            { "type": "image_generation" }
        ])
    );

    let input = body["input"].as_array().unwrap();
    assert_eq!(input.len(), 6);
    assert_eq!(
        input[0],
        json!({
            "role": "developer",
            "content": [{ "type": "input_text", "text": "Be concise." }]
        }),
        "the system prompt leads the cacheable prefix"
    );
    assert_eq!(
        input[2]["encrypted_content"], "previous-opaque-reasoning",
        "history must be sent back verbatim"
    );
    assert_eq!(
        input[5],
        json!({
            "role": "user",
            "content": [
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64,iVBORw0KGgo="
                },
                {
                    "type": "input_file",
                    "filename": "paper.pdf",
                    "file_data": "data:application/pdf;base64,JVBERi0x"
                },
                {
                    "type": "input_text",
                    "text": "Answer with an image."
                }
            ]
        })
    );
}

#[tokio::test]
async fn xai_uses_a_system_role_input_message_and_search_tools() {
    let mock = MockOpenAi::start(vec![MockResponse::json(
        200,
        json!({
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": "ok" }]
                }
            ]
        }),
    )]);
    let mut req = request();
    req.model = "grok-4.5".to_string();
    req.history = Vec::new();
    req.input = vec![ContentPart::Text {
        text: "Search X.".to_string(),
    }];
    req.thinking = ThinkingLevel::Max;
    req.web_search = true;
    req.image_generation = false;

    let response = client(&mock).chat(&req).await.unwrap();

    assert_eq!(response.text, "ok");
    let body = mock.requests()[0].json_body();
    assert_missing(&body, "instructions");
    assert_missing(&body, "max_output_tokens");
    // No max_effort is configured, so Max sends the default top tier.
    assert_eq!(body["reasoning"], json!({ "effort": "xhigh" }));
    assert_eq!(body["include"], json!(["reasoning.encrypted_content"]));
    assert_eq!(
        body["tools"],
        json!([{ "type": "web_search" }, { "type": "x_search" }])
    );
    assert_eq!(
        body["input"],
        json!([
            {
                "role": "system",
                "content": [{ "type": "input_text", "text": "Be concise." }]
            },
            {
                "role": "user",
                "content": [{ "type": "input_text", "text": "Search X." }]
            }
        ])
    );
}

#[tokio::test]
async fn meta_model_api_uses_responses_with_xhigh_search_and_no_generation() {
    let mock = MockOpenAi::start(vec![MockResponse::json(
        200,
        json!({
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": "ok" }]
                }
            ]
        }),
    )]);
    let mut req = request();
    req.model = "muse-spark-1.1".to_string();
    req.history = Vec::new();
    req.input = vec![ContentPart::Text {
        text: "Search the web.".to_string(),
    }];
    req.thinking = ThinkingLevel::Max;
    req.web_search = true;
    req.image_generation = false;

    let response = client(&mock).chat(&req).await.unwrap();

    assert_eq!(response.text, "ok");
    let body = mock.requests()[0].json_body();
    assert_missing(&body, "instructions");
    assert_eq!(body["reasoning"], json!({ "effort": "xhigh" }));
    assert_eq!(body["include"], json!(["reasoning.encrypted_content"]));
    assert_eq!(body["tools"], json!([{ "type": "web_search" }]));
    assert_eq!(
        body["input"],
        json!([
            {
                "role": "developer",
                "content": [{ "type": "input_text", "text": "Be concise." }]
            },
            {
                "role": "user",
                "content": [{ "type": "input_text", "text": "Search the web." }]
            }
        ])
    );
}

#[tokio::test]
async fn max_reasoning_sends_the_configured_max_effort() {
    let mock = MockOpenAi::start(vec![MockResponse::json(
        200,
        json!({
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": "ok" }]
                }
            ]
        }),
    )]);
    let mut req = request();
    req.history = Vec::new();
    req.thinking = ThinkingLevel::Max;
    req.web_search = false;
    req.image_generation = false;

    client(&mock)
        .with_max_effort(Some("max".to_string()))
        .chat(&req)
        .await
        .unwrap();

    let body = mock.requests()[0].json_body();
    assert_eq!(body["reasoning"], json!({ "effort": "max" }));
}

#[tokio::test]
async fn off_reasoning_sends_the_configured_off_effort() {
    let mock = MockOpenAi::start(vec![MockResponse::json(
        200,
        json!({
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": "ok" }]
                }
            ]
        }),
    )]);
    let mut req = request();
    req.history = Vec::new();
    req.thinking = ThinkingLevel::Off;
    req.web_search = false;
    req.image_generation = false;

    client(&mock)
        .with_off_effort(Some("minimal".to_string()))
        .with_max_effort(Some("max".to_string()))
        .chat(&req)
        .await
        .unwrap();

    let body = mock.requests()[0].json_body();
    assert_eq!(body["reasoning"], json!({ "effort": "minimal" }));
    assert_missing(&body, "include");
}

#[tokio::test]
async fn off_reasoning_and_no_options_omit_optional_fields() {
    let mock = MockOpenAi::start(vec![MockResponse::json(
        200,
        json!({
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": "ok" }]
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
    assert_missing(&body, "instructions");
    assert_eq!(
        body["input"],
        json!([{ "role": "user", "content": [{ "type": "input_text", "text": "Hi" }] }]),
        "no system prompt, no system message"
    );
    assert_missing(&body, "max_output_tokens");
    assert_missing(&body, "reasoning");
    assert_missing(&body, "include");
    assert_missing(&body, "tools");
}

#[tokio::test]
async fn xai_and_meta_request_encrypted_reasoning_even_when_reasoning_is_off() {
    // The mock's base URL names no provider, so each id is recognized by name.
    for model in [
        "grok-4.5",
        "muse-spark-1.1",
        "muse-wonder-1.0",
        "muse-ember-1.0",
    ] {
        let mock = MockOpenAi::start(vec![MockResponse::json(
            200,
            json!({
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{ "type": "output_text", "text": "ok" }]
                    }
                ]
            }),
        )]);
        let mut req = request();
        req.model = model.to_string();
        req.history = Vec::new();
        req.input = vec![ContentPart::Text {
            text: "Hi".to_string(),
        }];
        req.thinking = ThinkingLevel::Off;
        req.web_search = false;
        req.image_generation = false;

        client(&mock).chat(&req).await.unwrap();

        let body = mock.requests()[0].json_body();
        assert_missing(&body, "reasoning");
        assert_eq!(
            body["include"],
            json!(["reasoning.encrypted_content"]),
            "{model} reasons at every level and returns encrypted reasoning only on request"
        );
    }
}

#[tokio::test]
async fn refusal_content_returns_refusal_error() {
    let mock = MockOpenAi::start(vec![MockResponse::json(
        200,
        json!({
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{ "type": "refusal", "refusal": "I can't help with that." }]
                }
            ]
        }),
    )]);
    let mut req = request();
    req.image_generation = false;

    let error = client(&mock).chat(&req).await.unwrap_err();

    assert!(
        matches!(error.cause(), ProviderError::Refusal(message) if message == "I can't help with that.")
    );
}

fn incomplete(reason: &str, output: Value) -> MockResponse {
    MockResponse::json(
        200,
        json!({
            "status": "incomplete",
            "incomplete_details": { "reason": reason },
            "output": output
        }),
    )
}

fn partial_message() -> Value {
    json!([
        { "type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc" },
        {
            "type": "message",
            "role": "assistant",
            "status": "incomplete",
            "content": [{ "type": "output_text", "text": "The first half" }]
        }
    ])
}

#[tokio::test]
async fn incomplete_reply_at_the_output_limit_is_marked_as_cut_off() {
    let mock = MockOpenAi::start(vec![incomplete("max_output_tokens", partial_message())]);
    let mut req = request();
    req.image_generation = false;

    let response = client(&mock).chat(&req).await.unwrap();

    assert_eq!(response.text, format!("The first half{CUT_OFF_NOTE}"));
    assert_eq!(
        response.turn_items[1..],
        partial_message().as_array().unwrap()[..],
        "stored history keeps the provider's own items"
    );
}

#[tokio::test]
async fn incomplete_reply_with_only_reasoning_is_an_error() {
    let mock = MockOpenAi::start(vec![MockResponse::json(
        200,
        json!({
            "status": "incomplete",
            "incomplete_details": { "reason": "max_output_tokens" },
            "output": [{ "type": "reasoning", "id": "rs_1", "summary": [] }],
            "usage": { "input_tokens": 50, "output_tokens": 128_000 }
        }),
    )]);
    let mut req = request();
    req.image_generation = false;

    let error = client(&mock).chat(&req).await.unwrap_err();

    assert!(
        matches!(error.cause(), ProviderError::Api { status: 200, message } if message == OUTPUT_LIMIT_BEFORE_TEXT),
        "{error:?}"
    );
    let ProviderError::AfterAnswers { usages, .. } = &error else {
        panic!("the model ran: {error:?}");
    };
    assert_eq!(usages[0].unwrap().output_tokens, 128_000);
}

#[tokio::test]
async fn incomplete_reply_for_another_reason_gets_a_general_note() {
    let mock = MockOpenAi::start(vec![incomplete("something_new", partial_message())]);
    let mut req = request();
    req.image_generation = false;

    let response = client(&mock).chat(&req).await.unwrap();

    assert_eq!(response.text, format!("The first half{INCOMPLETE_NOTE}"));
}

#[tokio::test]
async fn incomplete_reply_stopped_by_the_content_filter_is_a_refusal() {
    let mock = MockOpenAi::start(vec![incomplete("content_filter", partial_message())]);
    let mut req = request();
    req.image_generation = false;

    let error = client(&mock).chat(&req).await.unwrap_err();

    assert!(
        matches!(error.cause(), ProviderError::Refusal(message) if message == CONTENT_FILTER_REFUSAL),
        "{error:?}"
    );
}

#[tokio::test]
async fn api_error_uses_responses_error_message() {
    let mock = MockOpenAi::start(vec![MockResponse::json(
        400,
        json!({
            "error": {
                "message": "invalid encrypted_content",
                "type": "invalid_request_error"
            }
        }),
    )]);
    let mut req = request();
    req.image_generation = false;

    let error = client(&mock).chat(&req).await.unwrap_err();

    assert!(
        matches!(error, ProviderError::Api { status: 400, message } if message == "invalid encrypted_content")
    );
}

fn context_length_error() -> MockResponse {
    MockResponse::json(
        400,
        json!({
            "error": {
                "message": "Your input exceeds the context window of this model.",
                "type": "invalid_request_error",
                "param": "input",
                "code": "context_length_exceeded"
            }
        }),
    )
}

#[tokio::test]
async fn openai_context_length_error_is_its_own_error() {
    let mock = MockOpenAi::start(vec![context_length_error()]);
    let mut req = request();
    req.image_generation = false;

    let error = client(&mock).chat(&req).await.unwrap_err();

    assert!(
        matches!(
            &error,
            ProviderError::ContextWindowExceeded { status: 400, .. }
        ),
        "{error:?}"
    );
}

#[tokio::test]
async fn xai_and_meta_errors_are_not_read_with_openai_codes() {
    for model in ["grok-4.7", "muse-wonder-1.0"] {
        let mock = MockOpenAi::start(vec![context_length_error()]);
        let mut req = request();
        req.model = model.to_string();
        req.image_generation = false;

        let error = client(&mock).chat(&req).await.unwrap_err();

        assert!(
            matches!(&error, ProviderError::Api { status: 400, .. }),
            "{model}: {error:?}"
        );
    }
}

#[tokio::test]
async fn metas_message_says_that_the_context_window_is_full() {
    let refused = |message: &str| {
        MockResponse::json(
            400,
            json!({ "error": {
                "message": message,
                "type": "invalid_request_error",
                "param": null,
                "code": null
            }}),
        )
    };
    let over_window = "You passed 1200064 input tokens and requested 1 output tokens. However, \
         the model's context length is only 1048576 tokens, resulting in a maximum input length \
         of 1048575 tokens. Please reduce the length of the input prompt";
    let uppercase = over_window.to_ascii_uppercase();
    for (model, message, recognized) in [
        ("muse-wonder-1.0", over_window, true),
        ("muse-wonder-1.0", uppercase.as_str(), true),
        ("muse-wonder-1.0", "Invalid value for 'input'.", false),
        ("grok-4.7", over_window, false),
        ("gpt-6.3-astra", over_window, false),
    ] {
        let mock = MockOpenAi::start(vec![refused(message)]);
        let mut req = request();
        req.model = model.to_string();
        req.image_generation = false;

        let error = client(&mock).chat(&req).await.unwrap_err();

        assert_eq!(
            matches!(
                &error,
                ProviderError::ContextWindowExceeded { status: 400, .. }
            ),
            recognized,
            "{model}: {error:?}"
        );
    }
}

#[tokio::test]
async fn xai_image_generation_sends_tool_and_detects_generated_media_types() {
    let mock = MockOpenAi::start(vec![MockResponse::json(
        200,
        json!({
            "id": "resp_xai_img",
            "object": "response",
            "output": [
                {
                    "type": "image_generation_call",
                    "id": "ig_1",
                    "status": "completed",
                    "result": "/9j/4AAQSkZJRg=="
                },
                {
                    "type": "image_generation_call",
                    "id": "ig_2",
                    "status": "completed",
                    "result": "UklGRh4AAABXRUJQ"
                },
                {
                    "type": "image_generation_call",
                    "id": "ig_3",
                    "status": "completed",
                    "result": "iVBORw0KGgo="
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": "Here you go." }]
                }
            ]
        }),
    )]);

    let mut req = request();
    req.model = "grok-4.7".to_string();
    req.web_search = false;
    req.image_generation = true;

    let response = client(&mock).chat(&req).await.unwrap();
    let body = mock.requests()[0].json_body();
    assert_eq!(body["tools"], json!([{ "type": "image_generation" }]));
    assert_eq!(response.text, "Here you go.");
    let media_types: Vec<&str> = response
        .images
        .iter()
        .map(|image| image.media_type.as_str())
        .collect();
    assert_eq!(media_types, vec!["image/jpeg", "image/webp", "image/png"]);
}

#[test]
fn responses_recognizes_provider_hosts_and_proxied_model_names() {
    for (url, model, xai, meta) in [
        ("https://api.grok.com/v1", "future-model", true, false),
        ("https://API.GROK.COM:443/v1", "future-model", true, false),
        ("https://api.x.ai/v1", "future-model", true, false),
        ("https://mtls.api.grok.com/v1", "future-model", true, false),
        ("https://api.meta.ai/v1", "future-model", false, true),
        ("https://proxy.test/api.grok.com", "custom", false, false),
        ("https://api.x.ai.example/v1", "custom", false, false),
        ("https://proxy.test/api.meta.ai", "custom", false, false),
        ("https://proxy.test/v1", "Grok-custom", true, false),
        ("https://proxy.test/v1", "Muse-custom", false, true),
        ("https://api.grok.com/v1", "muse-alias", true, false),
        ("https://api.meta.ai/v1", "grok-alias", false, true),
    ] {
        assert_eq!(
            tellm_openai::is_xai_endpoint(Some(url), model),
            xai,
            "{url} {model}"
        );
        assert_eq!(
            tellm_openai::is_meta_model_api_endpoint(Some(url), model),
            meta,
            "{url} {model}"
        );
    }
}

#[tokio::test]
async fn meta_image_generation_is_reported_unsupported_before_network() {
    let mut req = request();
    req.model = "muse-spark-1.1".to_string();
    req.image_generation = true;

    let error = Responses::new("test-key", Some("http://127.0.0.1:9".to_string()))
        .chat(&req)
        .await
        .unwrap_err();

    assert!(
        matches!(error, ProviderError::Unsupported(message) if message.contains("image_generation"))
    );
}

#[tokio::test]
async fn stalled_provider_request_times_out_instead_of_hanging() {
    let mock = MockOpenAi::start_stalled();
    let mut req = request();
    req.image_generation = false;

    let error = timeout(
        Duration::from_secs(2),
        short_timeout_client(&mock).chat(&req),
    )
    .await
    .expect("client future should complete within test timeout")
    .unwrap_err();

    assert!(matches!(error, ProviderError::Http(_)), "{error}");
    assert!(
        error.to_string().ends_with(": operation timed out"),
        "the cause is part of the message: {error}"
    );
    assert_eq!(mock.requests()[0].path, "/responses");
}

#[tokio::test]
async fn an_api_key_request_keeps_its_total_deadline_even_as_data_arrives() {
    let gap = Duration::from_millis(100);
    let mut reply = MockResponse::bytes(200, "application/json", "{");
    for _ in 0..4 {
        reply = reply.then_bytes(gap, " ");
    }
    let mock = MockOpenAi::start(vec![reply.then_bytes(gap, "}")]);
    let client = Responses::with_base_url_and_timeout(
        "test-key",
        Some(mock.base_url().to_string()),
        gap * 3,
    );

    let error = client.chat(&request()).await.unwrap_err();

    assert!(
        matches!(error, ProviderError::Http(ref e) if e.is_timeout()),
        "{error}"
    );
}

#[tokio::test]
async fn a_connection_closed_without_a_reply_names_that_cause() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        use std::io::Read;
        let (mut stream, _) = listener.accept().unwrap();
        let mut buffer = [0; 4096];
        let _ = stream.read(&mut buffer);
        // Closed with no response, as a proxy does when its upstream dies.
    });
    let mut req = request();
    req.image_generation = false;

    let error = Responses::new("test-key", Some(base_url))
        .chat(&req)
        .await
        .unwrap_err();

    let message = error.to_string();
    assert!(
        message.starts_with("http error: error sending request for url ("),
        "{message}"
    );
    assert!(
        message.contains("closed") && !message.contains("timed out"),
        "a dropped connection is told apart from a timeout: {message}"
    );
}

fn assert_missing(value: &Value, key: &str) {
    assert!(
        value.get(key).is_none(),
        "expected {key} to be omitted, got {value}"
    );
}

#[tokio::test]
async fn usage_counts_web_search_calls_and_splits_cached_input() {
    let mock = MockOpenAi::start(vec![MockResponse::json(
        200,
        json!({
            "output": [
                { "type": "web_search_call", "id": "ws_1", "status": "completed" },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": "Found it." }]
                }
            ],
            "usage": {
                "input_tokens": 9708,
                "input_tokens_details": { "cached_tokens": 5578 },
                "output_tokens": 167,
                "output_tokens_details": { "reasoning_tokens": 64 },
                "total_tokens": 9875
            }
        }),
    )]);

    let response = client(&mock).chat(&request()).await.unwrap();

    let usage = response.usage.unwrap();
    assert_eq!(usage.input_tokens, 4130);
    assert_eq!(usage.cached_input_tokens, 5578);
    assert_eq!(usage.output_tokens, 167);
    assert_eq!(usage.reasoning_tokens, 64);
    assert_eq!(usage.web_searches, 1);
}

#[tokio::test]
async fn a_non_json_error_page_keeps_its_status() {
    let mock = MockOpenAi::start(vec![MockResponse::bytes(
        502,
        "text/html",
        "<html><head><title>502 Bad Gateway</title></head><body>nginx</body></html>",
    )]);

    let error = client(&mock)
        .chat(&{
            let mut req = request();
            req.image_generation = false;
            req
        })
        .await
        .unwrap_err();

    assert!(
        matches!(&error, ProviderError::Api { status: 502, message } if message == "502 Bad Gateway"),
        "{error:?}"
    );
}

#[tokio::test]
async fn images_in_unsupported_formats_are_refused_before_sending() {
    let mock = MockOpenAi::start(Vec::new());
    let mut req = request();
    req.image_generation = false;
    req.input.push(ContentPart::Image {
        media_type: "image/heic".to_string(),
        base64: "AAAA".to_string(),
    });

    let error = client(&mock).chat(&req).await.unwrap_err();

    assert!(
        matches!(&error, ProviderError::Unsupported(message)
            if message == "OpenAI Responses does not support image media type image/heic"),
        "{error:?}"
    );
    assert!(mock.requests().is_empty());
}

fn file_question(model: &str, media_type: &str, name: &str) -> ChatRequest {
    let mut req = request();
    req.model = model.to_string();
    req.image_generation = false;
    req.input = vec![ContentPart::Document {
        media_type: media_type.to_string(),
        base64: "QUJD".to_string(),
        name: Some(name.to_string()),
    }];
    req
}

const DOCX: &str = "application/vnd.openxmlformats-officedocument.wordprocessingml.document";

#[tokio::test]
async fn openai_gets_office_files_and_meta_a_pdf_as_data_urls() {
    let data_url = |media_type: &str| format!("data:{media_type};base64,QUJD");
    let openai = [
        DOCX,
        "application/pdf",
        "application/msword",
        "application/rtf",
        "application/vnd.oasis.opendocument.text",
        "application/vnd.apple.pages",
        "application/vnd.ms-excel",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/vnd.ms-powerpoint",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "application/vnd.apple.keynote",
    ]
    .map(|media_type| {
        let item = json!({
            "type": "input_file",
            "filename": "report",
            "file_data": data_url(media_type)
        });
        ("gpt-6.2-astra", media_type, item)
    });
    let meta = (
        "muse-wonder-1.0",
        "application/pdf",
        json!({
            "type": "input_file",
            "filename": "report",
            "file_data": data_url("application/pdf")
        }),
    );
    for (model, media_type, expected) in openai.into_iter().chain([meta]) {
        let mock = MockOpenAi::start(vec![MockResponse::json(200, json!({ "output": [] }))]);

        let request = file_question(model, media_type, "report");
        client(&mock).chat(&request).await.unwrap();

        let body = mock.requests()[0].json_body();
        let last = body["input"].as_array().unwrap().last().unwrap();
        assert_eq!(last["content"], json!([expected]), "{model}");
    }
}

#[tokio::test]
async fn openai_gets_audio_and_meta_audio_and_video_in_their_documented_parts() {
    let audio = |media_type: &str| {
        json!({
            "type": "input_audio",
            "audio_url": format!("data:{media_type};base64,QUJD")
        })
    };
    let video = json!({
        "type": "input_video",
        "video_url": "data:video/mp4;base64,QUJD"
    });
    for (model, media_type, expected) in [
        ("gpt-6.3-astra", "audio/ogg", audio("audio/ogg")),
        ("gpt-6.3-astra", "audio/mpeg", audio("audio/mpeg")),
        ("gpt-6.3-astra", "audio/mp4", audio("audio/mp4")),
        ("gpt-6.3-astra", "audio/wav", audio("audio/wav")),
        ("gpt-6.3-astra", "audio/webm", audio("audio/webm")),
        ("muse-wonder-1.0", "audio/mpeg", audio("audio/mpeg")),
        ("muse-wonder-1.0", "audio/wav", audio("audio/wav")),
        ("muse-wonder-1.0", "video/mp4", video),
    ] {
        let mock = MockOpenAi::start(vec![MockResponse::json(200, json!({ "output": [] }))]);

        let request = file_question(model, media_type, "recording");
        client(&mock).chat(&request).await.unwrap();

        let body = mock.requests()[0].json_body();
        let last = body["input"].as_array().unwrap().last().unwrap();
        assert_eq!(last["content"], json!([expected]), "{model}");
    }
}

#[tokio::test]
async fn a_file_a_responses_provider_does_not_document_is_refused_before_sending() {
    for (model, media_type, name, endpoint) in [
        ("gpt-6.3-astra", "video/mp4", "clip.mp4", "OpenAI Responses"),
        ("gpt-6.3-astra", "audio/flac", "a.flac", "OpenAI Responses"),
        ("grok-4.7", "audio/ogg", "voice note", "xAI Responses"),
        ("grok-4.7", "video/mp4", "clip.mp4", "xAI Responses"),
        // Meta takes MP3 and WAV, not a Telegram voice note.
        (
            "muse-wonder-1.0",
            "audio/ogg",
            "voice note",
            "Meta Model API Responses",
        ),
        (
            "muse-wonder-1.0",
            "video/quicktime",
            "clip.mov",
            "Meta Model API Responses",
        ),
        (
            "gpt-6.2-astra",
            "application/vnd.oasis.opendocument.spreadsheet",
            "sums.ods",
            "OpenAI Responses",
        ),
        (
            "gpt-6.2-astra",
            "application/zip",
            "a.zip",
            "OpenAI Responses",
        ),
        ("grok-4.7", DOCX, "cv.docx", "xAI Responses"),
        (
            "muse-wonder-1.0",
            DOCX,
            "cv.docx",
            "Meta Model API Responses",
        ),
    ] {
        let mock = MockOpenAi::start(Vec::new());

        let request = file_question(model, media_type, name);
        let error = client(&mock).chat(&request).await.unwrap_err();

        assert!(
            matches!(&error, ProviderError::Unsupported(message)
                if *message == format!("{endpoint} does not support {media_type} files ({name})")),
            "{error:?}"
        );
        assert!(mock.requests().is_empty(), "{model}");
    }
}

#[tokio::test]
async fn xai_gets_a_file_as_plain_base64_with_its_type() {
    let mock = MockOpenAi::start(vec![MockResponse::json(200, json!({ "output": [] }))]);
    let mut req = request();
    req.model = "grok-4.7".to_string();
    req.image_generation = false;
    req.input = vec![ContentPart::Document {
        media_type: "application/pdf".to_string(),
        base64: "JVBERi0x".to_string(),
        name: Some("paper.pdf".to_string()),
    }];

    client(&mock).chat(&req).await.unwrap();

    let body = mock.requests()[0].json_body();
    assert_eq!(
        body["input"].as_array().unwrap().last().unwrap()["content"],
        json!([{
            "type": "input_file",
            "filename": "paper.pdf",
            "mime_type": "application/pdf",
            "file_data": "JVBERi0x"
        }])
    );
}

/// A request whose room has a research model: web search on, so the
/// research function is offered in place of the provider's search.
fn research_request() -> ChatRequest {
    let mut req = request();
    req.history = Vec::new();
    req.input = vec![ContentPart::Text {
        text: "What's the EUR to BGN rate?".to_string(),
    }];
    req.web_search = false;
    req.image_generation = false;
    req.research = true;
    req
}

fn research_call_item(call_id: &str, arguments: &str) -> Value {
    json!({
        "type": "function_call",
        "id": format!("fc_{call_id}"),
        "call_id": call_id,
        "name": "research",
        "arguments": arguments
    })
}

fn expected_research_tool() -> Value {
    json!({
        "type": "function",
        "name": "research",
        "description": research::TOOL_DESCRIPTION,
        "parameters": {
            "type": "object",
            "properties": {
                "brief": { "type": "string", "description": research::BRIEF_DESCRIPTION }
            },
            "required": ["brief"],
            "additionalProperties": false
        },
        "strict": true
    })
}

#[tokio::test]
async fn research_is_offered_as_a_function_and_its_calls_come_back_unanswered() {
    let output = json!([
        { "type": "reasoning", "id": "rs_1", "encrypted_content": "enc", "summary": [] },
        research_call_item("call_1", "{\"brief\":\"EUR to BGN rate today\"}"),
        research_call_item("call_2", "{\"brief\":\"  \"}"),
        {
            "type": "function_call",
            "id": "fc_3",
            "call_id": "call_3",
            "name": "lookup",
            "arguments": "{\"brief\":\"x\"}"
        },
        research_call_item("call_4", "not json")
    ]);
    let mock = MockOpenAi::start(vec![MockResponse::json(
        200,
        json!({ "status": "completed", "output": output }),
    )]);

    let response = client(&mock).chat(&research_request()).await.unwrap();

    let body = mock.requests()[0].json_body();
    assert_eq!(body["tools"], json!([expected_research_tool()]));
    assert_missing(&body, "tool_choice");
    assert_missing(&body, "parallel_tool_calls");

    assert_eq!(response.text, "");
    assert_eq!(
        response.research_calls,
        vec![
            ResearchCall {
                call_id: "call_1".to_string(),
                brief: Some("EUR to BGN rate today".to_string()),
            },
            ResearchCall {
                call_id: "call_2".to_string(),
                brief: None,
            },
            ResearchCall {
                call_id: "call_3".to_string(),
                brief: None,
            },
            ResearchCall {
                call_id: "call_4".to_string(),
                brief: None,
            },
        ]
    );
    assert_eq!(response.turn_items.len(), 6);
    assert_eq!(response.turn_items[0]["role"], "user");
    assert_eq!(response.turn_items[1..], output.as_array().unwrap()[..]);
}

#[tokio::test]
async fn a_continuation_answers_the_calls_with_the_same_tools_and_no_new_message() {
    let first_output = json!([
        { "type": "reasoning", "id": "rs_1", "encrypted_content": "enc", "summary": [] },
        research_call_item("call_1", "{\"brief\":\"EUR to BGN rate today\"}")
    ]);
    let answer = json!([{
        "type": "message",
        "role": "assistant",
        "content": [{ "type": "output_text", "text": "It's 1.95583." }]
    }]);
    let mock = MockOpenAi::start(vec![
        MockResponse::json(200, json!({ "output": first_output })),
        MockResponse::json(
            200,
            json!({ "output": answer, "usage": { "input_tokens": 900, "output_tokens": 12 } }),
        ),
    ]);
    let responses = client(&mock);

    let first = responses.chat(&research_request()).await.unwrap();
    let mut continuation = research_request();
    continuation.history = shared(first.turn_items.clone());
    continuation.input = Vec::new();
    continuation.research_results = vec![ResearchResult {
        call_id: "call_1".to_string(),
        output: "1.95583, fixed since 1999.".to_string(),
    }];
    let second = responses.chat(&continuation).await.unwrap();

    let requests = mock.requests();
    let (first_body, second_body) = (requests[0].json_body(), requests[1].json_body());
    assert_eq!(
        first_body["tools"].to_string(),
        second_body["tools"].to_string(),
        "the tool list is part of the cached prefix"
    );
    let input = second_body["input"].as_array().unwrap();
    assert_eq!(input.len(), 5);
    assert_eq!(input[0]["role"], "developer");
    assert_eq!(input[1]["role"], "user");
    assert_eq!(
        input[2]["encrypted_content"], "enc",
        "reasoning is replayed"
    );
    assert_eq!(input[3]["type"], "function_call");
    assert_eq!(
        input[4],
        json!({
            "type": "function_call_output",
            "call_id": "call_1",
            "output": "1.95583, fixed since 1999."
        })
    );

    assert_eq!(second.text, "It's 1.95583.");
    assert!(second.research_calls.is_empty());
    assert_eq!(
        second.turn_items[0], input[4],
        "the answers are part of the turn"
    );
    assert_eq!(second.turn_items[1..], answer.as_array().unwrap()[..]);
    assert_eq!(second.usage.unwrap().input_tokens, 900);
}

#[tokio::test]
async fn an_unfinished_reply_holding_a_call_is_an_error() {
    let mock = MockOpenAi::start(vec![incomplete(
        "max_output_tokens",
        json!([research_call_item("call_1", "{\"brief\":\"x\"}")]),
    )]);

    let error = client(&mock).chat(&research_request()).await.unwrap_err();

    assert!(
        matches!(error.cause(), ProviderError::Api { message, .. } if message.contains("calling research")),
        "{error:?}"
    );
}

#[tokio::test]
async fn a_call_without_a_call_id_is_an_error() {
    let mock = MockOpenAi::start(vec![MockResponse::json(
        200,
        json!({ "output": [{ "type": "function_call", "name": "research", "arguments": "{}" }] }),
    )]);

    let error = client(&mock).chat(&research_request()).await.unwrap_err();

    assert!(
        matches!(error.cause(), ProviderError::Api { message, .. } if message.contains("call_id")),
        "{error:?}"
    );
}

#[tokio::test]
async fn xai_and_meta_get_the_research_function_in_their_documented_shape() {
    for (model, strict) in [("grok-4.5", false), ("muse-spark-1.1", true)] {
        let mock = MockOpenAi::start(vec![MockResponse::json(
            200,
            json!({ "output": [{
                "type": "message",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": "ok" }]
            }] }),
        )]);
        let mut req = research_request();
        req.model = model.to_string();

        client(&mock).chat(&req).await.unwrap();

        let mut expected = expected_research_tool();
        if !strict {
            expected.as_object_mut().unwrap().remove("strict");
        }
        assert_eq!(
            mock.requests()[0].json_body()["tools"],
            json!([expected]),
            "{model}"
        );
    }
}

#[test]
fn research_as_text_keeps_the_facts_without_the_calls() {
    let turn = vec![
        json!({ "role": "user", "content": [{ "type": "input_text", "text": "rate?" }] }),
        json!({ "type": "reasoning", "id": "rs_1", "encrypted_content": "enc" }),
        research_call_item("call_1", "{\"brief\":\"EUR to BGN\"}"),
        research_call_item("call_2", "unreadable"),
        json!({ "type": "function_call_output", "call_id": "call_1", "output": "1.95583." }),
        json!({ "type": "function_call_output", "call_id": "call_2", "output": "Bad call." }),
        json!({
            "type": "message",
            "role": "assistant",
            "content": [{ "type": "output_text", "text": "It's 1.95583." }]
        }),
    ];

    let rewritten = research_as_text(shared(turn.clone()));

    assert_eq!(
        rewritten,
        shared(vec![
            turn[0].clone(),
            turn[1].clone(),
            json!({
                "role": "assistant",
                "content": research::exchange_as_text("EUR to BGN", "1.95583.")
            }),
            json!({
                "role": "assistant",
                "content": research::exchange_as_text("unreadable", "Bad call.")
            }),
            turn[6].clone(),
        ])
    );
    let plain = shared(vec![turn[0].clone(), turn[6].clone()]);
    assert_eq!(research_as_text(plain.clone()), plain);
}

#[test]
fn cited_sources_are_read_from_output_text_url_citations() {
    let output = vec![
        json!({ "type": "web_search_call", "action": { "type": "search", "query": "EUR BGN" } }),
        json!({
            "type": "message",
            "role": "assistant",
            "content": [
                {
                    "type": "output_text",
                    "text": "Fixed at 1.95583.",
                    "annotations": [
                        { "type": "url_citation", "start_index": 0, "end_index": 5, "url": "https://bnb.bg/r?utm_source=openai", "title": "BNB" },
                        { "type": "url_citation", "url": "https://bnb.bg/r?utm_source=openai", "title": "BNB again" },
                        { "type": "url_citation", "url": "https://ecb.europa.eu/r", "title": "ECB" }
                    ]
                },
                { "type": "refusal", "annotations": [{ "type": "url_citation", "url": "https://not-text" }] }
            ]
        }),
    ];

    let sources = cited_sources(&output);

    let pairs: Vec<(&str, &str)> = sources
        .iter()
        .map(|source| (source.title.as_str(), source.url.as_str()))
        .collect();
    assert_eq!(
        pairs,
        vec![
            ("BNB", "https://bnb.bg/r?utm_source=openai"),
            ("ECB", "https://ecb.europa.eu/r")
        ]
    );
}

#[tokio::test]
async fn extra_request_fields_merge_into_responses_body_and_stay_off_chatgpt_plan() {
    let mock = MockOpenAi::start(vec![
        MockResponse::json(
            200,
            json!({
                "status": "completed",
                "output": [{
                    "type": "message",
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": "ok" }]
                }]
            }),
        ),
        MockResponse::bytes(
            200,
            "text/event-stream",
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"plan ok\"}]}]}}\n\n",
        ),
    ]);
    let extra: serde_json::Map<String, Value> = serde_json::from_value(json!({
        "service_tier": "priority",
        "max_output_tokens": 16000,
        "store": true,
        "text": { "verbosity": "low" },
        "reasoning": { "effort": "low", "summary": "auto" }
    }))
    .unwrap();

    let mut req = request();
    req.image_generation = false;
    client(&mock)
        .with_request_fields(extra.clone())
        .chat(&req)
        .await
        .unwrap();

    let api_body = mock.requests()[0].json_body();
    assert_eq!(api_body["store"], false);
    assert_eq!(api_body["service_tier"], "priority");
    assert_eq!(api_body["max_output_tokens"], 16000);
    assert_eq!(api_body["text"], json!({ "verbosity": "low" }));
    assert_eq!(
        api_body["reasoning"],
        json!({ "effort": "high", "summary": "auto" })
    );

    client(&mock)
        .with_chatgpt_plan()
        .with_request_fields(extra)
        .chat(&req)
        .await
        .unwrap();
    let plan_body = mock.requests()[1].json_body();
    assert!(plan_body.get("service_tier").is_none());
    assert!(plan_body.get("max_output_tokens").is_none());
    assert!(plan_body.get("text").is_none());
    assert_eq!(plan_body["stream"], true);
}
