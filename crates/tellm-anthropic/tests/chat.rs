use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tellm_anthropic::{
    API_VERSION, Anthropic, CONTEXT_FULL_BEFORE_TEXT, CONTEXT_FULL_NOTE, CUT_OFF_NOTE,
    DEFAULT_MAX_TOKENS, MAX_TOKENS_PER_REQUEST_TIMEOUT, OUTPUT_LIMIT_BEFORE_TEXT,
    WEB_SEARCH_MAX_USES, WEB_SEARCH_TOOL_TYPE, request_timeout_for,
};
use tellm_core::research::{self, ResearchCall, ResearchResult};
use tellm_core::{ChatRequest, ContentPart, Provider, ProviderError, ThinkingLevel, shared};
use tellm_test_support::{MockHttpServer as MockAnthropic, MockResponse};
use tokio::time::timeout;

fn request() -> ChatRequest {
    ChatRequest {
        model: "claude-opus-4-8".to_string(),
        system: Some("Be precise.".to_string()),
        history: shared(vec![
            json!({
                "role": "user",
                "content": [{ "type": "text", "text": "Earlier question" }]
            }),
            json!({
                "role": "assistant",
                "content": [
                    {
                        "type": "web_search_tool_result",
                        "tool_use_id": "srvtoolu_1",
                        "content": [
                            {
                                "type": "web_search_result",
                                "title": "Source",
                                "url": "https://example.com",
                                "encrypted_content": "opaque-ciphertext"
                            }
                        ]
                    },
                    { "type": "text", "text": "Earlier answer" }
                ]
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
                text: "Summarize this.".to_string(),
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

fn client(mock: &MockAnthropic) -> Anthropic {
    Anthropic::new("test-key", Some(mock.base_url().to_string()))
}

fn short_timeout_client(mock: &MockAnthropic) -> Anthropic {
    Anthropic::with_base_url_and_timeout(
        "test-key",
        Some(mock.base_url().to_string()),
        Duration::from_millis(50),
    )
}

#[tokio::test]
async fn chat_maps_request_and_preserves_turn_items_verbatim() {
    let assistant_content = json!([
        { "type": "text", "text": "First " },
        {
            "type": "server_tool_use",
            "id": "srvtoolu_2",
            "name": "web_search",
            "input": { "query": "latest" }
        },
        {
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_2",
            "content": [
                {
                    "type": "web_search_result",
                    "url": "https://example.com/latest",
                    "title": "Latest",
                    "encrypted_content": "must-stay-verbatim",
                    "page_age": "July 4, 2026"
                }
            ]
        },
        { "type": "text", "text": "second." }
    ]);
    let mock = MockAnthropic::start(vec![MockResponse::json(
        200,
        json!({
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": assistant_content,
            "model": "claude-opus-4-8",
            "stop_reason": "end_turn",
            "stop_sequence": null,
            "usage": { "input_tokens": 10, "output_tokens": 20 }
        }),
    )]);

    let response = client(&mock).chat(&request()).await.unwrap();

    assert_eq!(response.text, "First second.");
    assert!(response.images.is_empty());
    assert_eq!(response.turn_items.len(), 2);
    assert_eq!(response.turn_items[0]["role"], "user");
    assert_eq!(response.turn_items[0]["content"][0]["type"], "image");
    assert_eq!(response.turn_items[0]["content"][1]["type"], "document");
    assert_eq!(
        response.turn_items[0]["content"][2]["text"],
        "Summarize this."
    );
    assert_eq!(
        response.turn_items[1],
        json!({ "role": "assistant", "content": assistant_content })
    );

    let requests = mock.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].method, "POST");
    assert_eq!(requests[0].path, "/v1/messages");
    assert_eq!(requests[0].header("authorization"), Some("Bearer test-key"));
    assert_eq!(requests[0].header("x-api-key"), None);
    assert_eq!(requests[0].header("anthropic-version"), Some("2026-10-21"));
    assert_eq!(API_VERSION, "2026-10-21");

    let body = requests[0].json_body();
    assert_eq!(body["model"], "claude-opus-4-8");
    assert_eq!(body["max_tokens"], tellm_anthropic::DEFAULT_MAX_TOKENS);
    assert_eq!(
        body["system"],
        json!([
            {
                "type": "text",
                "text": "Be precise.",
                "cache_control": { "type": "ephemeral" }
            }
        ])
    );
    assert_eq!(
        body["thinking"],
        json!({ "type": "adaptive" }),
        "adaptive thinking should not use budget_tokens"
    );
    assert_eq!(body["output_config"], json!({ "effort": "high" }));
    assert_eq!(
        body["tools"],
        json!([
            {
                "type": WEB_SEARCH_TOOL_TYPE,
                "name": "web_search",
                "allowed_callers": ["direct"],
                "max_uses": WEB_SEARCH_MAX_USES
            }
        ])
    );

    assert_eq!(
        body["cache_control"],
        json!({ "type": "ephemeral" }),
        "automatic caching covers the whole conversation"
    );
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 3);
    assert_eq!(
        messages[0],
        json!({
            "role": "user",
            "content": [{
                "type": "text",
                "text": "Earlier question",
                "cache_control": { "type": "ephemeral" }
            }]
        }),
        "the previous request's end gets its own breakpoint"
    );
    assert_eq!(
        messages[1]["content"][0]["content"][0]["encrypted_content"], "opaque-ciphertext",
        "history must be sent back verbatim"
    );
    assert_eq!(
        messages[2],
        json!({
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "iVBORw0KGgo="
                    }
                },
                {
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": "JVBERi0x"
                    }
                },
                { "type": "text", "text": "Summarize this." }
            ]
        })
    );
}

#[tokio::test]
async fn pause_turn_continues_with_paused_assistant_message() {
    let paused_assistant_content = json!([
        {
            "type": "server_tool_use",
            "id": "srvtoolu_pause",
            "name": "web_search",
            "input": { "query": "long search" }
        },
        {
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_pause",
            "content": [
                {
                    "type": "web_search_result",
                    "url": "https://example.com/search",
                    "title": "Search",
                    "encrypted_content": "pause-turn-ciphertext"
                }
            ]
        }
    ]);
    let final_assistant_content = json!([
        { "type": "text", "text": "Final answer." }
    ]);
    let mock = MockAnthropic::start(vec![
        MockResponse::json(
            200,
            json!({
                "content": paused_assistant_content,
                "stop_reason": "pause_turn"
            }),
        ),
        MockResponse::json(
            200,
            json!({
                "content": final_assistant_content,
                "stop_reason": "end_turn"
            }),
        ),
    ]);

    let response = client(&mock).chat(&request()).await.unwrap();

    assert_eq!(response.text, "Final answer.");
    assert_eq!(response.turn_items.len(), 3);
    assert_eq!(
        response.turn_items[1],
        json!({ "role": "assistant", "content": paused_assistant_content })
    );
    assert_eq!(
        response.turn_items[2],
        json!({ "role": "assistant", "content": final_assistant_content })
    );

    let requests = mock.requests();
    assert_eq!(requests.len(), 2);
    let second_body = requests[1].json_body();
    let second_messages = second_body["messages"].as_array().unwrap();
    assert_eq!(second_messages.len(), 4);
    assert_eq!(
        second_messages[3],
        json!({ "role": "assistant", "content": paused_assistant_content }),
        "pause_turn continuation must resend the paused assistant message"
    );
    assert_eq!(
        second_messages[2]["content"][2]["cache_control"],
        json!({ "type": "ephemeral" }),
        "the continuation marks where the paused request ended"
    );
    assert!(!response.turn_items[0].to_string().contains("cache_control"));
}

#[tokio::test]
async fn off_reasoning_and_no_system_or_search_omit_optional_fields() {
    let mock = MockAnthropic::start(vec![MockResponse::json(
        200,
        json!({
            "content": [{ "type": "text", "text": "ok" }],
            "stop_reason": "end_turn"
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

    let response = client(&mock).chat(&req).await.unwrap();

    assert_eq!(response.text, "ok");
    let body = mock.requests()[0].json_body();
    assert_eq!(body["max_tokens"], tellm_anthropic::DEFAULT_MAX_TOKENS);
    assert_missing(&body, "system");
    assert_missing(&body, "thinking");
    assert_missing(&body, "output_config");
    assert_missing(&body, "tools");
}

#[tokio::test]
async fn refusal_stop_reason_returns_refusal_error() {
    let mock = MockAnthropic::start(vec![MockResponse::json(
        200,
        json!({
            "content": [{ "type": "text", "text": "I can't help with that." }],
            "stop_reason": "refusal"
        }),
    )]);

    let error = client(&mock).chat(&request()).await.unwrap_err();

    assert!(
        matches!(error.cause(), ProviderError::Refusal(message) if message == "I can't help with that.")
    );
}

#[tokio::test]
async fn pre_output_refusal_uses_stop_details_message() {
    let mock = MockAnthropic::start(vec![MockResponse::json(
        200,
        json!({
            "content": [],
            "stop_reason": "refusal",
            "stop_details": {
                "category": "safety",
                "explanation": "The request was declined by safety policy."
            }
        }),
    )]);

    let error = client(&mock).chat(&request()).await.unwrap_err();

    assert!(
        matches!(error.cause(), ProviderError::Refusal(message) if message == "The request was declined by safety policy.")
    );
}

#[tokio::test]
async fn max_tokens_stop_marks_the_reply_as_cut_off() {
    let assistant_content = json!([
        { "type": "thinking", "thinking": "", "signature": "sig-1" },
        { "type": "text", "text": "The first half of the answer" }
    ]);
    let mock = MockAnthropic::start(vec![MockResponse::json(
        200,
        json!({
            "content": assistant_content,
            "stop_reason": "max_tokens"
        }),
    )]);

    let response = client(&mock).chat(&request()).await.unwrap();

    assert_eq!(
        response.text,
        format!("The first half of the answer{CUT_OFF_NOTE}")
    );
    assert_eq!(
        response.turn_items[1],
        json!({ "role": "assistant", "content": assistant_content }),
        "the note is for the user; stored history keeps the model's own content"
    );
}

#[tokio::test]
async fn max_tokens_stop_before_any_text_is_an_error_not_an_empty_turn() {
    let mock = MockAnthropic::start(vec![MockResponse::json(
        200,
        json!({
            "content": [{ "type": "thinking", "thinking": "", "signature": "sig-1" }],
            "stop_reason": "max_tokens"
        }),
    )]);

    let error = client(&mock).chat(&request()).await.unwrap_err();

    assert!(
        matches!(error.cause(), ProviderError::Api { status: 200, message } if message == OUTPUT_LIMIT_BEFORE_TEXT)
    );
}

#[tokio::test]
async fn context_window_stop_marks_the_reply_as_cut_off() {
    let assistant_content = json!([{ "type": "text", "text": "The first half" }]);
    let mock = MockAnthropic::start(vec![MockResponse::json(
        200,
        json!({
            "content": assistant_content,
            "stop_reason": "model_context_window_exceeded"
        }),
    )]);

    let response = client(&mock).chat(&request()).await.unwrap();

    assert_eq!(response.text, format!("The first half{CONTEXT_FULL_NOTE}"));
    assert_eq!(
        response.turn_items[1],
        json!({ "role": "assistant", "content": assistant_content })
    );
}

#[tokio::test]
async fn context_window_stop_before_any_text_is_a_context_window_error() {
    let mock = MockAnthropic::start(vec![MockResponse::json(
        200,
        json!({
            "content": [{ "type": "thinking", "thinking": "", "signature": "sig-1" }],
            "stop_reason": "model_context_window_exceeded",
            "usage": { "input_tokens": 990_000, "output_tokens": 10_000 }
        }),
    )]);

    let error = client(&mock).chat(&request()).await.unwrap_err();

    assert!(
        matches!(error.cause(), ProviderError::ContextWindowExceeded { status: 200, message } if message == CONTEXT_FULL_BEFORE_TEXT),
        "{error:?}"
    );
    let answered = answered_before(&error);
    assert_eq!(answered.len(), 1, "the model ran, so it was billed");
    assert_eq!(answered[0].unwrap().output_tokens, 10_000);
}

/// What each request answered before the failure reported.
fn answered_before(error: &ProviderError) -> &[Option<tellm_core::Usage>] {
    match error {
        ProviderError::AfterAnswers { usages, .. } => usages,
        _ => &[],
    }
}

fn paused() -> MockResponse {
    MockResponse::json(
        200,
        json!({
            "content": [{ "type": "text", "text": "Part one. " }],
            "stop_reason": "pause_turn",
            "usage": { "input_tokens": 900, "output_tokens": 40 }
        }),
    )
}

#[tokio::test]
async fn cancellation_before_a_continuation_keeps_the_first_requests_usage() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let mock = MockAnthropic::start(vec![paused()]);
    let first = AtomicBool::new(true);
    let error = client(&mock)
        .with_request_guard(move || first.swap(false, Ordering::Relaxed))
        .chat(&request())
        .await
        .unwrap_err();

    assert!(matches!(error.cause(), ProviderError::Cancelled));
    assert_eq!(mock.requests().len(), 1);
    let [Some(usage)] = answered_before(&error) else {
        panic!("one answer should be counted: {error:?}");
    };
    assert_eq!((usage.input_tokens, usage.output_tokens), (900, 40));
}

#[tokio::test]
async fn a_paused_reply_stops_at_the_callers_limit_of_requests() {
    let mock = MockAnthropic::start(vec![paused(), paused(), paused()]);
    let limited = ChatRequest {
        max_requests: Some(2),
        ..request()
    };

    let error = client(&mock).chat(&limited).await.unwrap_err();

    assert_eq!(mock.requests().len(), 2);
    assert_eq!(answered_before(&error).len(), 2);
    assert!(error.to_string().contains("pause_turn"), "{error}");
}

#[tokio::test]
async fn a_failed_continuation_reports_the_paused_request_before_it() {
    let mock = MockAnthropic::start(vec![
        paused(),
        MockResponse::json(
            400,
            json!({ "error": {
                "type": "invalid_request_error",
                "message": "prompt is too long: 1000001 tokens > 1000000 maximum"
            }}),
        ),
    ]);

    let error = client(&mock).chat(&request()).await.unwrap_err();

    assert!(
        matches!(
            error.cause(),
            ProviderError::ContextWindowExceeded { status: 400, .. }
        ),
        "{error:?}"
    );
    let answered = answered_before(&error);
    assert_eq!(answered.len(), 1);
    assert_eq!(answered[0].unwrap().input_tokens, 900);
}

#[tokio::test]
async fn api_error_uses_anthropic_error_message() {
    let mock = MockAnthropic::start(vec![MockResponse::json(
        400,
        json!({
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": "encrypted_content is invalid"
            }
        }),
    )]);

    let error = client(&mock).chat(&request()).await.unwrap_err();

    assert!(
        matches!(error, ProviderError::Api { status: 400, message } if message == "encrypted_content is invalid")
    );
}

#[tokio::test]
async fn a_prompt_over_the_context_window_is_its_own_error() {
    let mock = MockAnthropic::start(vec![MockResponse::json(
        400,
        json!({
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": "prompt is too long: 1048577 tokens > 1048576 maximum"
            }
        }),
    )]);

    let error = client(&mock).chat(&request()).await.unwrap_err();

    assert!(
        matches!(
            &error,
            ProviderError::ContextWindowExceeded { status: 400, message }
                if message.starts_with("prompt is too long")
        ),
        "{error:?}"
    );
}

#[tokio::test]
async fn a_request_over_the_byte_limit_is_too_large_like_one_over_the_window() {
    let error_of = |kind: &str| {
        MockResponse::json(
            413,
            json!({
                "type": "error",
                "error": { "type": kind, "message": "Request exceeds the maximum size" }
            }),
        )
    };
    let mock = MockAnthropic::start(vec![error_of("request_too_large"), error_of("api_error")]);

    let error = client(&mock).chat(&request()).await.unwrap_err();
    assert!(
        matches!(
            &error,
            ProviderError::ContextWindowExceeded { status: 413, .. }
        ),
        "{error:?}"
    );

    let error = client(&mock).chat(&request()).await.unwrap_err();
    assert!(
        matches!(&error, ProviderError::Api { status: 413, .. }),
        "only the documented type: {error:?}"
    );
}

#[tokio::test]
async fn other_errors_mentioning_a_long_prompt_stay_ordinary_api_errors() {
    // Only the documented 400 invalid_request_error means the context window.
    let mock = MockAnthropic::start(vec![MockResponse::json(
        529,
        json!({
            "type": "error",
            "error": { "type": "overloaded_error", "message": "prompt is too long to queue" }
        }),
    )]);

    let error = client(&mock).chat(&request()).await.unwrap_err();

    assert!(
        matches!(error, ProviderError::Api { status: 529, .. }),
        "{error:?}"
    );
}

#[tokio::test]
async fn image_generation_is_reported_unsupported_before_network() {
    let mut req = request();
    req.image_generation = true;

    let error = Anthropic::new("test-key", Some("http://127.0.0.1:9".to_string()))
        .chat(&req)
        .await
        .unwrap_err();

    assert!(
        matches!(error, ProviderError::Unsupported(message) if message.contains("image generation"))
    );
}

#[tokio::test]
async fn stalled_provider_request_times_out_instead_of_hanging() {
    let mock = MockAnthropic::start_stalled();

    let error = timeout(
        Duration::from_secs(2),
        short_timeout_client(&mock).chat(&request()),
    )
    .await
    .expect("client future should complete within test timeout")
    .unwrap_err();

    assert!(matches!(error, ProviderError::Http(_)), "{error}");
    assert_eq!(mock.requests()[0].path, "/v1/messages");
}

#[tokio::test]
async fn max_reasoning_sends_max_unless_another_tier_is_configured() {
    for (configured, expected) in [(None, "max"), (Some("xhigh"), "xhigh")] {
        let mock = MockAnthropic::start(vec![MockResponse::json(
            200,
            json!({
                "content": [{ "type": "text", "text": "ok" }],
                "stop_reason": "end_turn"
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
        assert_eq!(body["thinking"], json!({ "type": "adaptive" }));
        assert_eq!(
            body["output_config"],
            json!({ "effort": expected }),
            "configured max_effort: {configured:?}"
        );
    }
}

#[tokio::test]
async fn off_reasoning_sends_the_configured_off_effort_without_asking_for_thinking() {
    let mock = MockAnthropic::start(vec![MockResponse::json(
        200,
        json!({
            "content": [{ "type": "text", "text": "ok" }],
            "stop_reason": "end_turn"
        }),
    )]);
    let mut req = request();
    req.history = Vec::new();
    req.thinking = ThinkingLevel::Off;

    client(&mock)
        .with_off_effort(Some("low".to_string()))
        .with_max_effort(Some("xhigh".to_string()))
        .chat(&req)
        .await
        .unwrap();

    let body = mock.requests()[0].json_body();
    assert_eq!(body["output_config"], json!({ "effort": "low" }));
    assert_missing(&body, "thinking");
}

#[tokio::test]
async fn max_tokens_is_16000_unless_another_limit_is_configured() {
    for (configured, expected) in [(None, 16_000), (Some(21_000), 21_000)] {
        let mock = MockAnthropic::start(vec![MockResponse::json(
            200,
            json!({
                "content": [{ "type": "text", "text": "ok" }],
                "stop_reason": "end_turn"
            }),
        )]);

        client(&mock)
            .with_max_tokens(configured)
            .chat(&request())
            .await
            .unwrap();

        let body = mock.requests()[0].json_body();
        assert_eq!(
            body["max_tokens"], expected,
            "configured max_output_tokens: {configured:?}"
        );
    }
}

#[test]
fn request_timeout_grows_with_the_output_limit_and_never_shrinks() {
    let base = Duration::from_secs(600);

    assert_eq!(request_timeout_for(base, 4_096), base);
    assert_eq!(request_timeout_for(base, DEFAULT_MAX_TOKENS), base);
    assert_eq!(
        request_timeout_for(base, MAX_TOKENS_PER_REQUEST_TIMEOUT),
        base
    );
    let at_64k = request_timeout_for(base, 64_000);
    assert!(
        (Duration::from_secs(1800)..Duration::from_secs(1801)).contains(&at_64k),
        "{at_64k:?}"
    );
}

#[tokio::test]
async fn a_larger_output_limit_waits_longer_before_timing_out() {
    let mock = MockAnthropic::start_stalled();
    let started = Instant::now();

    let error = timeout(
        Duration::from_secs(5),
        short_timeout_client(&mock)
            .with_max_tokens(Some(64_000))
            .chat(&request()),
    )
    .await
    .expect("client future should complete within test timeout")
    .unwrap_err();

    assert!(matches!(error, ProviderError::Http(_)), "{error}");
    // The 50 ms base is tripled for a 64000-token limit.
    let waited = started.elapsed();
    assert!(waited >= Duration::from_millis(140), "{waited:?}");
}

fn assert_missing(value: &Value, key: &str) {
    assert!(
        value.get(key).is_none(),
        "expected {key} to be omitted, got {value}"
    );
}

#[tokio::test]
async fn usage_keeps_cache_buckets_apart_and_sums_pause_turn_requests() {
    let mock = MockAnthropic::start(vec![
        MockResponse::json(
            200,
            json!({
                "content": [{ "type": "text", "text": "Part one. " }],
                "stop_reason": "pause_turn",
                "usage": {
                    "input_tokens": 21,
                    "cache_creation_input_tokens": 188086,
                    "cache_read_input_tokens": 0,
                    "output_tokens": 393,
                    "server_tool_use": { "web_search_requests": 2 }
                }
            }),
        ),
        MockResponse::json(
            200,
            json!({
                "content": [{ "type": "text", "text": "Part two." }],
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 30,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 188086,
                    "output_tokens": 100
                }
            }),
        ),
    ]);

    let response = client(&mock).chat(&request()).await.unwrap();

    let usage = response.usage.expect("usage from both requests");
    assert_eq!(usage.input_tokens, 51);
    assert_eq!(usage.cache_write_tokens, 188086);
    assert_eq!(usage.cached_input_tokens, 188086);
    assert_eq!(usage.output_tokens, 493);
    assert_eq!(usage.web_searches, 2);
    assert_eq!(usage.reported_cost_usd, None);
    assert_eq!(
        usage.context_size(),
        30 + 188086 + 100,
        "the conversation's size is the last request's, which resent the first; \
         the billed sum would count the cached prompt twice"
    );
    let per_request = response.billable_usages();
    assert_eq!(
        per_request.len(),
        2,
        "pause_turn keeps per-request usage for tier pricing"
    );
    assert_eq!(per_request[0].total_input_tokens(), 21 + 188086);
    assert_eq!(per_request[0].output_tokens, 393);
    assert_eq!(per_request[0].web_searches, 2);
    assert_eq!(per_request[1].total_input_tokens(), 30 + 188086);
    assert_eq!(per_request[1].output_tokens, 100);
}

#[tokio::test]
async fn a_reply_without_a_usage_block_reports_no_usage() {
    let mock = MockAnthropic::start(vec![MockResponse::json(
        200,
        json!({
            "content": [{ "type": "text", "text": "Answer." }],
            "stop_reason": "end_turn"
        }),
    )]);

    let response = client(&mock).chat(&request()).await.unwrap();

    assert_eq!(response.usage, None);
}

#[tokio::test]
async fn a_non_json_error_page_keeps_its_status() {
    let mock = MockAnthropic::start(vec![MockResponse::bytes(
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
async fn images_in_unsupported_formats_are_refused_before_sending() {
    let mock = MockAnthropic::start(Vec::new());
    let mut req = request();
    req.input.push(ContentPart::Image {
        media_type: "image/heic".to_string(),
        base64: "AAAA".to_string(),
    });

    let error = client(&mock).chat(&req).await.unwrap_err();

    assert!(
        matches!(&error, ProviderError::Unsupported(message)
            if message == "Anthropic Messages does not support image media type image/heic"),
        "{error:?}"
    );
    assert!(mock.requests().is_empty());
}

#[tokio::test]
async fn a_file_other_than_a_pdf_is_refused_before_sending() {
    let mock = MockAnthropic::start(Vec::new());
    let mut req = request();
    req.input.push(ContentPart::Document {
        media_type: "application/msword".to_string(),
        base64: "AAAA".to_string(),
        name: Some("cv.doc".to_string()),
    });

    let error = client(&mock).chat(&req).await.unwrap_err();

    assert!(
        matches!(&error, ProviderError::Unsupported(message)
            if message == "Anthropic Messages does not support application/msword files (cv.doc)"),
        "{error:?}"
    );
    assert!(mock.requests().is_empty());
}

/// A request whose room has a research model: web search on, so the
/// research function is offered in place of Anthropic's search.
fn research_request() -> ChatRequest {
    let mut req = request();
    req.model = "claude-fable-5-2".to_string();
    req.history = Vec::new();
    req.input = vec![ContentPart::Text {
        text: "What's the EUR to BGN rate?".to_string(),
    }];
    req.web_search = false;
    req.research = true;
    req
}

fn tool_use(id: &str, input: Value) -> Value {
    json!({ "type": "tool_use", "id": id, "name": "research", "input": input })
}

#[tokio::test]
async fn research_is_offered_as_a_client_tool_and_its_calls_come_back_unanswered() {
    let content = json!([
        { "type": "thinking", "thinking": "", "signature": "sig-1" },
        tool_use("toolu_1", json!({ "brief": "EUR to BGN rate today" })),
        tool_use("toolu_2", json!({ "brief": " " })),
        { "type": "tool_use", "id": "toolu_3", "name": "lookup", "input": { "brief": "x" } }
    ]);
    let mock = MockAnthropic::start(vec![MockResponse::json(
        200,
        json!({ "content": content, "stop_reason": "tool_use" }),
    )]);

    let response = client(&mock).chat(&research_request()).await.unwrap();

    let body = mock.requests()[0].json_body();
    assert_eq!(
        body["tools"],
        json!([{
            "name": "research",
            "description": research::TOOL_DESCRIPTION,
            "input_schema": research::parameters_schema()
        }])
    );
    assert_missing(&body, "tool_choice");
    assert_eq!(response.text, "");
    assert_eq!(
        response.research_calls,
        vec![
            ResearchCall {
                call_id: "toolu_1".to_string(),
                brief: Some("EUR to BGN rate today".to_string()),
            },
            ResearchCall {
                call_id: "toolu_2".to_string(),
                brief: None,
            },
            ResearchCall {
                call_id: "toolu_3".to_string(),
                brief: None,
            },
        ]
    );
    assert_eq!(response.turn_items.len(), 2);
    assert_eq!(response.turn_items[0]["role"], "user");
    assert_eq!(
        response.turn_items[1],
        json!({ "role": "assistant", "content": content })
    );
}

#[tokio::test]
async fn a_continuation_puts_the_results_first_and_replays_the_thinking() {
    let calling = json!([
        { "type": "thinking", "thinking": "", "signature": "sig-1" },
        tool_use("toolu_1", json!({ "brief": "EUR to BGN rate today" }))
    ]);
    let answer = json!([{ "type": "text", "text": "It's 1.95583." }]);
    let mock = MockAnthropic::start(vec![
        MockResponse::json(
            200,
            json!({ "content": calling, "stop_reason": "tool_use" }),
        ),
        MockResponse::json(200, json!({ "content": answer, "stop_reason": "end_turn" })),
    ]);
    let anthropic = client(&mock);

    let first = anthropic.chat(&research_request()).await.unwrap();
    let mut continuation = research_request();
    continuation.history = shared(first.turn_items.clone());
    continuation.input = Vec::new();
    continuation.research_results = vec![ResearchResult {
        call_id: "toolu_1".to_string(),
        output: "1.95583, fixed since 1999.".to_string(),
    }];
    let second = anthropic.chat(&continuation).await.unwrap();

    let requests = mock.requests();
    let (first_body, second_body) = (requests[0].json_body(), requests[1].json_body());
    assert_eq!(
        first_body["tools"].to_string(),
        second_body["tools"].to_string(),
        "the tool list is part of the cached prefix"
    );
    let messages = second_body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 3);
    assert_eq!(
        messages[1],
        json!({ "role": "assistant", "content": calling }),
        "the thinking block comes back unmodified"
    );
    let results = json!({
        "role": "user",
        "content": [{
            "type": "tool_result",
            "tool_use_id": "toolu_1",
            "content": "1.95583, fixed since 1999."
        }]
    });
    assert_eq!(messages[2], results);

    assert_eq!(second.text, "It's 1.95583.");
    assert!(second.research_calls.is_empty());
    assert_eq!(
        second.turn_items,
        vec![results, json!({ "role": "assistant", "content": answer })]
    );
}

/// Whether a text block anywhere inside `value` carries citations.
fn has_citations(value: &Value) -> bool {
    match value {
        Value::Object(map) => {
            map.get("citations")
                .and_then(Value::as_array)
                .is_some_and(|citations| !citations.is_empty())
                || map.values().any(has_citations)
        }
        Value::Array(items) => items.iter().any(has_citations),
        _ => false,
    }
}

/// What API version 2026-10-21 rejects with HTTP 400 (checked 2026-12-12
/// against platform.claude.com, the 2026-10-21 migration guide): a sampling
/// parameter, a `document` block directly in an assistant message, and a
/// text block with non-empty `citations` anywhere in a user message,
/// `search_result` and `tool_result` content included.
fn assert_accepted_by_2026_10_21(body: &Value) {
    for key in ["temperature", "top_p", "top_k"] {
        assert!(body.get(key).is_none(), "the request sends {key}");
    }
    for message in body["messages"].as_array().unwrap() {
        if message["role"] == "assistant" {
            let content = message["content"].as_array().unwrap();
            assert!(
                content.iter().all(|block| block["type"] != "document"),
                "a document block in an assistant message: {message}"
            );
        } else {
            assert!(
                !has_citations(message),
                "citations in a user message: {message}"
            );
        }
    }
}

#[tokio::test]
async fn a_research_turn_after_a_cited_reply_meets_api_version_2026_10_21() {
    let cited = json!([{
        "type": "web_search_result_location",
        "url": "https://bnb.bg/rate",
        "title": "BNB",
        "encrypted_index": "x",
        "cited_text": "1.95583"
    }]);
    // An earlier reply from Claude's own search, which carries citations.
    let earlier = vec![
        json!({ "role": "user", "content": [{ "type": "text", "text": "Is the lev pegged?" }] }),
        json!({ "role": "assistant", "content": [
            { "type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search",
              "input": { "query": "BGN peg" } },
            { "type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": [{
                "type": "web_search_result", "title": "BNB", "url": "https://bnb.bg/rate",
                "encrypted_content": "opaque-ciphertext"
            }] },
            { "type": "text", "text": "Yes, to the euro.", "citations": cited }
        ] }),
    ];
    let mock = MockAnthropic::start(vec![
        MockResponse::json(
            200,
            json!({
                "content": [
                    { "type": "thinking", "thinking": "", "signature": "sig-1" },
                    tool_use("toolu_1", json!({ "brief": "EUR to BGN rate today" }))
                ],
                "stop_reason": "tool_use"
            }),
        ),
        MockResponse::json(
            200,
            json!({
                "content": [{ "type": "text", "text": "It's 1.95583.", "citations": cited }],
                "stop_reason": "end_turn"
            }),
        ),
        MockResponse::json(
            200,
            json!({
                "content": [{ "type": "text", "text": "About 0.51 US dollars." }],
                "stop_reason": "end_turn"
            }),
        ),
    ]);
    let anthropic = client(&mock);

    // The user sends a document, and the reply calls the research function.
    let mut ask = research_request();
    ask.history = shared(earlier.clone());
    ask.input = vec![
        ContentPart::Document {
            media_type: "application/pdf".to_string(),
            base64: "JVBERi0x".to_string(),
            name: Some("rates.pdf".to_string()),
        },
        ContentPart::Text {
            text: "What's the EUR to BGN rate?".to_string(),
        },
    ];
    let first = anthropic.chat(&ask).await.unwrap();

    // The findings, with the research model's sources, as research.rs
    // writes them.
    let mut answer = research_request();
    answer.history = shared([earlier, first.turn_items].concat());
    answer.input = Vec::new();
    answer.research_results = vec![ResearchResult {
        call_id: "toolu_1".to_string(),
        output: "1.95583, fixed since 1999.\n\nSources:\n- [BNB](https://bnb.bg/rate)".to_string(),
    }];
    let second = anthropic.chat(&answer).await.unwrap();

    // The next turn has research off, so the exchange is rewritten as text.
    let mut next = research_request();
    next.history = tellm_anthropic::research_as_text(
        [answer.history.clone(), shared(second.turn_items)].concat(),
    );
    next.input = vec![ContentPart::Text {
        text: "And in US dollars?".to_string(),
    }];
    next.research = false;
    anthropic.chat(&next).await.unwrap();

    let requests = mock.requests();
    assert_eq!(requests.len(), 3);
    for request in &requests {
        assert_eq!(request.header("anthropic-version"), Some("2026-10-21"));
        let body = request.json_body();
        assert!(
            has_citations(&body),
            "each request replays a cited reply, so the check covers citations"
        );
        assert_accepted_by_2026_10_21(&body);
    }
}

#[tokio::test]
async fn a_call_cut_off_by_the_output_limit_is_an_error() {
    for (stop_reason, expected) in [
        (
            "max_tokens",
            tellm_anthropic::RESEARCH_CALL_OVER_OUTPUT_LIMIT,
        ),
        (
            "model_context_window_exceeded",
            tellm_anthropic::RESEARCH_CALL_OVER_CONTEXT_WINDOW,
        ),
        ("end_turn", "stopped with \"end_turn\""),
    ] {
        let mock = MockAnthropic::start(vec![MockResponse::json(
            200,
            json!({
                "content": [
                    { "type": "text", "text": "Let me check." },
                    tool_use("toolu_1", json!({}))
                ],
                "stop_reason": stop_reason
            }),
        )]);

        let error = client(&mock).chat(&research_request()).await.unwrap_err();

        let message = match error.cause() {
            ProviderError::Api { message, .. } => message,
            ProviderError::ContextWindowExceeded { message, .. } => {
                assert_eq!(stop_reason, "model_context_window_exceeded");
                message
            }
            other => panic!("{stop_reason}: {other:?}"),
        };
        assert!(message.contains(expected), "{stop_reason}: {message}");
    }
}

#[tokio::test]
async fn a_tool_call_without_an_id_is_an_error() {
    let mock = MockAnthropic::start(vec![MockResponse::json(
        200,
        json!({
            "content": [{ "type": "tool_use", "name": "research", "input": { "brief": "x" } }],
            "stop_reason": "tool_use"
        }),
    )]);

    let error = client(&mock).chat(&research_request()).await.unwrap_err();

    assert!(
        matches!(error.cause(), ProviderError::Api { message, .. } if message.contains("without an id")),
        "{error:?}"
    );
}

#[tokio::test]
async fn each_request_marks_where_the_previous_one_ended_and_stores_no_markers() {
    let mock = MockAnthropic::start(vec![
        MockResponse::json(
            200,
            json!({
                "content": [tool_use("toolu_1", json!({ "brief": "EUR to BGN rate today" }))],
                "stop_reason": "tool_use"
            }),
        ),
        MockResponse::json(
            200,
            json!({
                "content": [{ "type": "text", "text": "It's 1.95583." }],
                "stop_reason": "end_turn"
            }),
        ),
    ]);
    let anthropic = client(&mock);

    let first = anthropic.chat(&research_request()).await.unwrap();
    let mut continuation = research_request();
    continuation.history = shared(first.turn_items.clone());
    continuation.input = Vec::new();
    continuation.research_results = vec![ResearchResult {
        call_id: "toolu_1".to_string(),
        output: "1.95583, fixed since 1999.".to_string(),
    }];
    let second = anthropic.chat(&continuation).await.unwrap();

    let requests = mock.requests();
    let (first_body, second_body) = (requests[0].json_body(), requests[1].json_body());
    for body in [&first_body, &second_body] {
        assert_eq!(body["cache_control"], json!({ "type": "ephemeral" }));
    }
    assert!(
        first_body["messages"][0]["content"][0]
            .get("cache_control")
            .is_none(),
        "a first message has no earlier request to mark"
    );
    assert_eq!(
        second_body["messages"][0]["content"][0]["cache_control"],
        json!({ "type": "ephemeral" }),
        "the first request ended at the question"
    );
    assert!(
        second_body["messages"][2]["content"][0]
            .get("cache_control")
            .is_none(),
        "the final message is left to automatic caching"
    );
    for item in first.turn_items.iter().chain(&second.turn_items) {
        assert!(!item.to_string().contains("cache_control"), "{item}");
    }
    assert_eq!(continuation.history, shared(first.turn_items));
}

#[tokio::test]
async fn a_one_off_request_without_tools_caches_only_the_system_prompt() {
    let reply = || {
        MockResponse::json(
            200,
            json!({
                "content": [{ "type": "text", "text": "Done." }],
                "stop_reason": "end_turn"
            }),
        )
    };
    let mock = MockAnthropic::start(vec![reply(), reply(), reply()]);
    let anthropic = client(&mock);
    let question = |one_off, web_search| ChatRequest {
        model: "claude-fable-5-2".to_string(),
        system: Some("Be precise.".to_string()),
        input: vec![ContentPart::Text {
            text: "A long pasted text.".to_string(),
        }],
        web_search,
        one_off,
        ..ChatRequest::default()
    };

    // A message-mode turn; one that searches; a chat's first turn, which
    // has no history either but is read back by the next turn.
    for request in [
        question(true, false),
        question(true, true),
        question(false, false),
    ] {
        anthropic.chat(&request).await.unwrap();
    }

    let bodies: Vec<_> = mock
        .requests()
        .iter()
        .map(|request| request.json_body())
        .collect();
    assert!(bodies[0].get("cache_control").is_none());
    for body in &bodies[1..] {
        assert_eq!(body["cache_control"], json!({ "type": "ephemeral" }));
    }
    for body in &bodies {
        assert_eq!(
            body["system"][0]["cache_control"],
            json!({ "type": "ephemeral" })
        );
    }
}

#[tokio::test]
async fn extra_request_fields_merge_into_body_without_overwriting_tellm_keys() {
    let mock = MockAnthropic::start(vec![MockResponse::json(
        200,
        json!({
            "content": [{ "type": "text", "text": "ok" }],
            "stop_reason": "end_turn"
        }),
    )]);
    let extra: serde_json::Map<String, serde_json::Value> = serde_json::from_value(json!({
        "service_tier": "auto",
        "model": "should-not-overwrite",
        "max_tokens": 1,
        "output_config": {
            "effort": "low",
            "format": { "type": "json_object" }
        }
    }))
    .unwrap();

    let req = request();
    client(&mock)
        .with_request_fields(extra)
        .chat(&req)
        .await
        .unwrap();

    let body = mock.requests()[0].json_body();
    assert_eq!(body["model"], req.model);
    assert_eq!(body["max_tokens"], DEFAULT_MAX_TOKENS);
    assert_eq!(body["service_tier"], "auto");
    assert_eq!(
        body["output_config"],
        json!({
            "effort": "high",
            "format": { "type": "json_object" }
        })
    );
}
