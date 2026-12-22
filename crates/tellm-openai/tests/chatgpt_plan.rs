//! Requests on a ChatGPT plan: streamed, and refused features stay local.

use std::time::Duration;

use serde_json::{Value, json};
use tellm_core::{ChatRequest, ContentPart, Provider, ProviderError, ThinkingLevel};
use tellm_openai::Responses;
use tellm_test_support::{MockHttpServer, MockResponse};

fn request() -> ChatRequest {
    ChatRequest {
        model: "gpt-6.3-astra".to_string(),
        system: Some("Be concise.".to_string()),
        history: Vec::new(),
        input: vec![ContentPart::Text {
            text: "Hello".to_string(),
        }],
        thinking: ThinkingLevel::High,
        web_search: true,
        image_generation: false,
        research: false,
        research_results: Vec::new(),
        one_off: false,
        max_requests: None,
    }
}

fn plan(server: &MockHttpServer) -> Responses {
    Responses::with_base_url_and_timeout(
        "plan-access-token",
        Some(server.base_url().to_string()),
        Duration::from_secs(10),
    )
    .with_chatgpt_plan()
}

fn sse(events: &[Value]) -> Vec<u8> {
    events
        .iter()
        .map(|event| {
            format!(
                "event: {}\ndata: {event}\n\n",
                event["type"].as_str().unwrap()
            )
        })
        .collect::<String>()
        .into_bytes()
}

fn stream_response(events: &[Value]) -> MockResponse {
    MockResponse::bytes(200, "text/event-stream", sse(events))
}

fn message(text: &str) -> Value {
    json!({
        "type": "message",
        "role": "assistant",
        "content": [{ "type": "output_text", "text": text, "annotations": [] }]
    })
}

fn finished(status: &str, output: Value) -> Value {
    json!({
        "type": format!("response.{status}"),
        "response": {
            "status": status,
            "output": output,
            "usage": {
                "input_tokens": 12,
                "output_tokens": 5,
                "input_tokens_details": { "cached_tokens": 2 },
                "output_tokens_details": { "reasoning_tokens": 1 }
            }
        }
    })
}

// Shorten the ten-minute wait. Each keep-alive arrives comfortably inside
// it, but four of them take longer than one whole wait.
const WAIT: Duration = Duration::from_millis(300);
const GAP: Duration = Duration::from_millis(100);

fn slow_reply(keep_alives: usize, final_gap: Duration) -> MockResponse {
    let mut reply = stream_response(&[json!({ "type": "response.created" })]);
    for _ in 0..keep_alives {
        reply = reply.then_bytes(GAP, ": keep-alive\n\n");
    }
    let done = finished("completed", json!([message("Finally")]));
    reply.then_bytes(final_gap, sse(&[done]))
}

async fn read_slow_reply(reply: MockResponse) -> Result<String, ProviderError> {
    let server = MockHttpServer::start(vec![reply]);
    let client = Responses::with_base_url_and_timeout(
        "plan-access-token",
        Some(server.base_url().to_string()),
        WAIT,
    )
    .with_chatgpt_plan();
    let response = client.chat(&request()).await;
    assert_eq!(server.requests().len(), 1);
    response.map(|response| response.text)
}

#[tokio::test]
async fn a_plan_stream_can_outlast_the_non_streamed_deadline() {
    let text = read_slow_reply(slow_reply(4, GAP)).await.unwrap();
    assert_eq!(text, "Finally");
}

#[tokio::test]
async fn a_plan_stream_that_goes_silent_still_times_out() {
    let error = read_slow_reply(slow_reply(1, WAIT * 2)).await.unwrap_err();
    assert!(
        matches!(error, ProviderError::Http(ref e) if e.is_timeout()),
        "{error}"
    );
}

#[tokio::test]
async fn keep_alives_cannot_hold_a_room_forever() {
    let error = read_slow_reply(slow_reply(24, GAP)).await.unwrap_err();
    assert!(
        matches!(error, ProviderError::Http(ref e) if e.is_timeout()),
        "{error}"
    );
}

#[tokio::test]
async fn a_plan_request_is_streamed_and_read_to_the_finished_response() {
    let reasoning = json!({ "type": "reasoning", "id": "rs_1", "encrypted_content": "opaque" });
    let server = MockHttpServer::start(vec![stream_response(&[
        json!({ "type": "response.created", "response": { "status": "in_progress" } }),
        json!({ "type": "response.output_text.delta", "delta": "Hi" }),
        json!({ "type": "response.output_item.done", "item": message("Hi there") }),
        finished("completed", json!([reasoning, message("Hi there")])),
    ])]);

    let response = plan(&server).chat(&request()).await.unwrap();

    assert_eq!(response.text, "Hi there");
    let usage = response.usage.unwrap();
    assert_eq!(
        (usage.input_tokens, usage.cached_input_tokens),
        (10, 2),
        "{usage:?}"
    );
    assert_eq!(
        response.turn_items.len(),
        3,
        "user message, reasoning, reply"
    );
    assert_eq!(response.turn_items[1]["encrypted_content"], "opaque");

    let sent = &server.requests()[0];
    assert_eq!(sent.path, "/responses");
    assert_eq!(
        sent.header("authorization"),
        Some("Bearer plan-access-token")
    );
    let body = sent.json_body();
    assert_eq!(body["stream"], true);
    assert_eq!(body["store"], false);
    assert_eq!(body["input"][0]["role"], "developer");
    assert_eq!(body["tools"], json!([{ "type": "web_search" }]));
    for refused in [
        "background",
        "max_output_tokens",
        "temperature",
        "previous_response_id",
        "prompt_cache_retention",
        "metadata",
        "user",
        "instructions",
    ] {
        assert!(body.get(refused).is_none(), "{refused} must not be sent");
    }
}

#[tokio::test]
async fn a_finished_response_without_output_uses_the_streamed_items() {
    let server = MockHttpServer::start(vec![stream_response(&[
        json!({ "type": "response.output_item.done", "item": message("From the items") }),
        finished("completed", json!([])),
    ])]);

    let response = plan(&server).chat(&request()).await.unwrap();

    assert_eq!(response.text, "From the items");
}

#[tokio::test]
async fn an_incomplete_plan_reply_keeps_its_text_with_a_note() {
    let mut incomplete = finished("incomplete", json!([message("Partial")]));
    incomplete["response"]["incomplete_details"] = json!({ "reason": "interrupted" });
    let server = MockHttpServer::start(vec![stream_response(&[incomplete])]);

    let response = plan(&server).chat(&request()).await.unwrap();

    assert!(response.text.starts_with("Partial"), "{}", response.text);
    assert!(
        response.text.len() > "Partial".len(),
        "a closing note follows"
    );
}

#[tokio::test]
async fn a_usage_limit_mid_stream_is_a_usage_limit_error() {
    let server = MockHttpServer::start(vec![stream_response(&[
        json!({ "type": "response.output_text.delta", "delta": "Hal" }),
        json!({
            "type": "response.failed",
            "response": {
                "status": "failed",
                "error": {
                    "code": "subscription_sharing_usage_limit_exceeded",
                    "message": "You have reached your usage limit."
                }
            }
        }),
    ])]);

    let error = plan(&server).chat(&request()).await.unwrap_err();

    let ProviderError::UsageLimit { message, .. } = error else {
        panic!("expected a usage limit, got {error:?}");
    };
    assert!(
        message.contains("subscription_sharing_usage_limit_exceeded"),
        "{message}"
    );
}

#[tokio::test]
async fn a_reply_that_fails_mid_stream_keeps_the_usage_it_reported() {
    let failed = |usage: Value| {
        stream_response(&[json!({
            "type": "response.failed",
            "response": {
                "status": "failed",
                "error": { "code": "server_error", "message": "boom" },
                "usage": usage
            }
        })])
    };
    let server = MockHttpServer::start(vec![
        failed(json!({ "input_tokens": 70, "output_tokens": 5 })),
        failed(Value::Null),
    ]);
    let client = plan(&server);

    let error = client.chat(&request()).await.unwrap_err();
    let ProviderError::AfterAnswers { usages, .. } = &error else {
        panic!("the reply reported usage: {error:?}");
    };
    assert_eq!(usages[0].unwrap().output_tokens, 5);

    let error = client.chat(&request()).await.unwrap_err();
    assert!(matches!(error, ProviderError::Api { .. }), "{error:?}");
}

#[tokio::test]
async fn a_usage_limit_before_the_stream_is_a_usage_limit_error() {
    let server = MockHttpServer::start(vec![MockResponse::json(
        429,
        json!({ "error": {
            "code": "subscription_sharing_usage_limit_exceeded",
            "message": "Usage limit reached.",
            "param": null
        }}),
    )]);

    let error = plan(&server).chat(&request()).await.unwrap_err();

    assert!(
        matches!(error, ProviderError::UsageLimit { status: 429, .. }),
        "{error:?}"
    );
}

#[tokio::test]
async fn plan_errors_keep_their_code_param_and_admission_detail() {
    let server = MockHttpServer::start(vec![
        MockResponse::json(
            400,
            json!({ "error": {
                "code": "subscription_sharing_unsupported_capability",
                "message": "Not available on this route.",
                "param": "tools[0]"
            }}),
        ),
        MockResponse::json(403, json!({ "detail": "Region not supported." })),
        stream_response(&[json!({
            "type": "error",
            "code": "subscription_sharing_usage_unavailable",
            "message": "Usage could not be checked.",
            "param": null
        })]),
    ]);
    let client = plan(&server);

    let refused = client.chat(&request()).await.unwrap_err().to_string();
    assert!(
        refused.contains("subscription_sharing_unsupported_capability, param tools[0]"),
        "{refused}"
    );
    let admission = client.chat(&request()).await.unwrap_err().to_string();
    assert!(
        admission.contains("403") && admission.contains("Region not supported."),
        "{admission}"
    );
    let in_stream = client.chat(&request()).await.unwrap_err().to_string();
    assert!(
        in_stream.contains("subscription_sharing_usage_unavailable"),
        "{in_stream}"
    );
}

#[tokio::test]
async fn a_stream_that_stops_before_the_reply_finished_is_an_error() {
    let server = MockHttpServer::start(vec![stream_response(&[
        json!({ "type": "response.output_text.delta", "delta": "Half an" }),
    ])]);

    let error = plan(&server).chat(&request()).await.unwrap_err();

    assert!(
        error
            .to_string()
            .contains("ended before the reply finished"),
        "{error}"
    );
}

#[tokio::test]
async fn image_generation_and_research_are_refused_without_a_request() {
    let server = MockHttpServer::start(Vec::new());
    let client = plan(&server);

    let mut images = request();
    images.image_generation = true;
    let error = client.chat(&images).await.unwrap_err();
    assert!(
        error.to_string().contains("image generation"),
        "the reply's /imagegen tip matches on this: {error}"
    );

    let mut research = request();
    research.web_search = false;
    research.research = true;
    assert!(matches!(
        client.chat(&research).await.unwrap_err(),
        ProviderError::Unsupported(_)
    ));
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn a_plan_reads_files_but_refuses_audio_and_video_before_sending() {
    let file = |media_type: &str, name: &str| ContentPart::Document {
        media_type: media_type.to_string(),
        base64: "QUJD".to_string(),
        name: Some(name.to_string()),
    };
    for (media_type, name) in [("audio/ogg", "voice note"), ("video/mp4", "clip.mp4")] {
        let server = MockHttpServer::start(Vec::new());
        let mut ask = request();
        ask.input.push(file(media_type, name));

        let error = plan(&server).chat(&ask).await.unwrap_err();

        assert!(
            matches!(&error, ProviderError::Unsupported(message) if *message
                == format!("a ChatGPT plan does not support {media_type} files ({name})")),
            "{error:?}"
        );
        assert!(server.requests().is_empty(), "{name}");
    }

    let done = finished("completed", json!([message("Read.")]));
    let server = MockHttpServer::start(vec![stream_response(&[done])]);
    let mut ask = request();
    ask.input = vec![file("application/pdf", "a.pdf")];
    assert_eq!(plan(&server).chat(&ask).await.unwrap().text, "Read.");
}
