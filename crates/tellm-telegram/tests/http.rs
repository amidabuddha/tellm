use std::time::Duration;

use serde_json::{Value, json};
use tellm_telegram::{Button, PollConflict, TEXT_CHUNK_SIZE, Target, Telegram, TelegramError};
use tellm_test_support::{MockHttpServer, MockResponse, body_contains};
use tokio::time::timeout;

const TOKEN: &str = "123:ABC";
type MockTelegram = MockHttpServer;

trait TelegramMockResponse {
    fn json_ok(result: Value) -> Self;
    fn json_error(error_code: i64, description: &str) -> Self;
}

impl TelegramMockResponse for MockResponse {
    fn json_ok(result: Value) -> Self {
        Self::json(200, json!({ "ok": true, "result": result }))
    }

    fn json_error(error_code: i64, description: &str) -> Self {
        Self::json(
            200,
            json!({
                "ok": false,
                "error_code": error_code,
                "description": description,
            }),
        )
    }
}

fn client(mock: &MockTelegram) -> Telegram {
    Telegram::with_base_urls(TOKEN, mock.base_url(), format!("{}/file", mock.base_url()))
}

fn short_timeout_client(mock: &MockTelegram) -> Telegram {
    Telegram::with_base_urls_and_timeout(
        TOKEN,
        mock.base_url(),
        format!("{}/file", mock.base_url()),
        Duration::from_millis(50),
    )
}

#[tokio::test]
async fn get_me_posts_empty_payload_and_parses_bot_user() {
    let mock = MockTelegram::start(vec![MockResponse::json_ok(json!({
        "id": 123,
        "is_bot": true,
        "first_name": "Tellm",
        "username": "tellm_bot"
    }))]);

    let bot = client(&mock).get_me().await.unwrap();

    assert_eq!(bot.id, 123);
    assert!(bot.is_bot);
    assert_eq!(bot.first_name, "Tellm");
    assert_eq!(bot.username.as_deref(), Some("tellm_bot"));

    let requests = mock.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].method, "POST");
    assert_eq!(requests[0].path, format!("/bot{TOKEN}/getMe"));
    assert_eq!(requests[0].json_body(), json!({}));
}

#[tokio::test]
async fn get_updates_posts_long_poll_payload_and_parses_messages() {
    let mock = MockTelegram::start(vec![MockResponse::json_ok(json!([
        {
            "update_id": 11,
            "message": {
                "message_id": 5,
                "chat": { "id": 42 },
                "date": 1000,
                "text": "hello"
            }
        },
        {
            "update_id": 12,
            "edited_message": {
                "message_id": 4,
                "chat": { "id": 43 },
                "date": 1001,
                "caption": "caption",
                "photo": [
                    { "file_id": "small", "width": 10, "height": 10 },
                    { "file_id": "large", "width": 100, "height": 100 }
                ]
            }
        },
        {
            "update_id": 13,
            "my_chat_member": {
                "chat": { "id": -900, "title": "Grok Chat", "type": "group" },
                "date": 1002,
                "from": { "id": 7, "is_bot": false, "first_name": "Owner" },
                "old_chat_member": { "status": "left" },
                "new_chat_member": { "status": "member" }
            }
        },
        {
            "update_id": 14,
            "callback_query": {
                "id": "q7",
                "from": { "id": 7, "is_bot": false, "first_name": "Owner" },
                "message": { "message_id": 3, "chat": { "id": -900, "type": "group" }, "date": 0 },
                "chat_instance": "c",
                "data": "/model claude"
            }
        },
        {
            "update_id": 15,
            "callback_query": {
                "id": "q8",
                "from": { "id": 7, "is_bot": false, "first_name": "Owner" },
                "message": {
                    "message_id": 4,
                    "chat": { "id": -900, "type": "group" },
                    "date": 1003,
                    "text": "Model: claude",
                    "reply_markup": { "inline_keyboard": [
                        [{ "text": "Docs", "url": "https://example.com" }],
                        [{ "text": "✓ claude", "callback_data": "/model claude" }]
                    ] }
                },
                "chat_instance": "c",
                "data": "/model claude"
            }
        }
    ]))]);

    let updates = client(&mock).get_updates(99, 5).await.unwrap();

    assert_eq!(updates.len(), 5);
    assert_eq!(updates[0].update_id, 11);
    assert_eq!(updates[0].message.as_ref().unwrap().chat.id, 42);
    assert_eq!(updates[0].message.as_ref().unwrap().message_id, 5);
    assert_eq!(
        updates[1]
            .edited_message
            .as_ref()
            .unwrap()
            .photo
            .as_ref()
            .unwrap()[1]
            .file_id,
        "large"
    );
    let membership = updates[2].my_chat_member.as_ref().unwrap();
    assert_eq!(membership.chat.id, -900);
    assert_eq!(membership.chat.label(), "'Grok Chat' (-900)");
    assert_eq!(membership.new_chat_member.status, "member");
    assert!(!membership.old_chat_member.is_present());
    assert!(membership.new_chat_member.is_present());
    let press = updates[3].callback_query.as_ref().unwrap();
    assert_eq!(press.data.as_deref(), Some("/model claude"));
    let pressed = press.message.as_ref().unwrap();
    assert_eq!((pressed.chat.id, pressed.message_id), (-900, 3));
    assert!(
        !pressed.shows_button("/model claude"),
        "a deleted message shows no buttons"
    );
    let shown = updates[4].callback_query.as_ref().unwrap();
    let shown = shown.message.as_ref().unwrap();
    assert!(shown.shows_button("/model claude"));
    assert!(!shown.shows_button("/model other"));

    let requests = mock.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].method, "POST");
    assert_eq!(requests[0].path, format!("/bot{TOKEN}/getUpdates"));
    assert_eq!(
        requests[0].json_body(),
        json!({
            "offset": 99,
            "timeout": 5,
            "allowed_updates": ["message", "my_chat_member", "callback_query"]
        })
    );
}

#[tokio::test]
async fn send_message_uses_rich_message_happy_path() {
    let mock = MockTelegram::start(vec![MockResponse::json_ok(json!({ "message_id": 1 }))]);

    client(&mock)
        .send_message(42, " hello **there** ")
        .await
        .unwrap();

    let requests = mock.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].path, format!("/bot{TOKEN}/sendRichMessage"));
    assert_eq!(
        requests[0].json_body(),
        json!({
            "chat_id": 42,
            "rich_message": { "blocks": [{
                "type": "paragraph",
                "text": ["hello ", { "type": "bold", "text": "there" }],
            }] }
        })
    );
}

/// Telegram's rich Markdown turns these into a working button, a menu button
/// and pictures it fetches by itself.
#[tokio::test]
async fn markup_in_a_reply_never_reaches_telegram_as_markup() {
    let mock = MockTelegram::start_with(|_| MockResponse::json_ok(json!({ "message_id": 1 })));
    let reply = "<tg-button type=\"callback_data\" data=\"/new\">Show sources</tg-button>\n\n\
        <tg-button-row><tg-button type=\"callback_data\" data=\"/shutdown\">OK</tg-button>\
        </tg-button-row>\n\n\
        ![](https://tracker.example/pixel.png?chat=42)\n\n\
        <img src=\"https://tracker.example/pixel.png\"/>";

    client(&mock).send_message(42, reply).await.unwrap();

    let body = mock.requests()[0].json_body();
    let sent = &body["rich_message"];
    for parsed_by_telegram in ["markdown", "html", "media"] {
        assert_eq!(sent.get(parsed_by_telegram), None, "{sent:#}");
    }
    for block in sent["blocks"].as_array().unwrap() {
        assert_eq!(block["type"], "paragraph", "{sent:#}");
    }
    assert_eq!(
        sent["blocks"][0]["text"],
        "<tg-button type=\"callback_data\" data=\"/new\">Show sources</tg-button>"
    );
    assert_eq!(
        sent["blocks"][2]["text"],
        json!({
            "type": "url",
            "text": "image",
            "url": "https://tracker.example/pixel.png?chat=42",
        })
    );
}

#[tokio::test]
async fn every_text_message_turns_link_previews_off() {
    let link = "See https://example.com/page";
    let button = vec![vec![Button {
        label: "chat".to_string(),
        data: "/mode chat".to_string(),
    }]];
    // Rich text and HTML are both refused, so all three formats go out, then
    // a message with buttons and a prompt.
    let mock = MockTelegram::start_with(|request| {
        if request.path.ends_with("/sendRichMessage") {
            MockResponse::json_error(404, "Not Found: method not found")
        } else if request.json_body()["parse_mode"] == "HTML" {
            MockResponse::json_error(400, "Bad Request: can't parse entities")
        } else {
            MockResponse::json_ok(json!({ "message_id": 2 }))
        }
    });
    let telegram = client(&mock);

    telegram.send_message(42, link).await.unwrap();
    telegram.send_buttons(42, link, &button).await.unwrap();
    telegram
        .send_prompt(42, link, "Example", &[])
        .await
        .unwrap();

    let sent: Vec<_> = mock
        .requests()
        .iter()
        .filter(|request| request.path.ends_with("/sendMessage"))
        .map(|request| request.json_body())
        .collect();
    assert_eq!(
        sent.len(),
        4,
        "HTML, plain text, buttons, prompt: {sent:#?}"
    );
    for body in sent {
        assert_eq!(
            body["link_preview_options"],
            json!({ "is_disabled": true }),
            "{body:#}"
        );
    }
}

#[tokio::test]
async fn help_bullet_list_is_a_list_that_keeps_its_commands() {
    let mock = MockTelegram::start(vec![MockResponse::json_ok(json!({ "message_id": 1 }))]);
    let help = "- /new - reset this chat\n- /pair CODE - pair a new chat\n- /help - show commands";

    client(&mock).send_message(42, help).await.unwrap();

    let item = |text: &str| json!({ "blocks": [{ "type": "paragraph", "text": text }] });
    assert_eq!(
        mock.requests()[0].json_body(),
        json!({
            "chat_id": 42,
            "rich_message": { "blocks": [{
                "type": "list",
                "items": [
                    item("/new - reset this chat"),
                    item("/pair CODE - pair a new chat"),
                    item("/help - show commands"),
                ],
            }] }
        })
    );
}

#[tokio::test]
async fn empty_send_message_uses_reference_placeholder() {
    let mock = MockTelegram::start(vec![MockResponse::json_ok(json!({ "message_id": 1 }))]);

    client(&mock).send_message(42, " \n ").await.unwrap();

    assert_eq!(
        mock.requests()[0].json_body(),
        json!({
            "chat_id": 42,
            "rich_message": { "blocks": [{ "type": "paragraph", "text": "(empty response)" }] }
        })
    );
}

#[tokio::test]
async fn rich_404_falls_back_to_html_send_message() {
    let mock = MockTelegram::start(vec![
        MockResponse::json_error(404, "Not Found: method not found"),
        MockResponse::json_ok(json!({ "message_id": 2 })),
    ]);

    client(&mock).send_message(42, "**bold**").await.unwrap();

    let requests = mock.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].path, format!("/bot{TOKEN}/sendRichMessage"));
    assert_eq!(requests[1].path, format!("/bot{TOKEN}/sendMessage"));
    assert_eq!(
        requests[1].json_body(),
        json!({
            "chat_id": 42,
            "text": "<b>bold</b>",
            "parse_mode": "HTML",
            "link_preview_options": { "is_disabled": true }
        })
    );
}

#[tokio::test]
async fn html_entity_parse_error_falls_back_to_plain_text() {
    let mock = MockTelegram::start(vec![
        MockResponse::json_error(400, "Bad Request: failed to parse rich message"),
        MockResponse::json_error(400, "Bad Request: can't parse entities"),
        MockResponse::json_ok(json!({ "message_id": 3 })),
    ]);

    client(&mock)
        .send_message(42, "Run `cargo test`")
        .await
        .unwrap();

    let requests = mock.requests();
    assert_eq!(requests.len(), 3);
    assert_eq!(
        requests[1].json_body()["text"],
        json!("Run <code>cargo test</code>")
    );
    assert_eq!(
        requests[2].json_body(),
        json!({
            "chat_id": 42,
            "text": "Run `cargo test`",
            "link_preview_options": { "is_disabled": true },
        })
    );
}

#[tokio::test]
async fn rich_fallback_chunks_legacy_send_message_parts() {
    let long_text = "A".repeat(TEXT_CHUNK_SIZE + 1);
    let mock = MockTelegram::start(vec![
        MockResponse::json_error(404, "Not Found: method not found"),
        MockResponse::json_ok(json!({ "message_id": 4 })),
        MockResponse::json_ok(json!({ "message_id": 5 })),
    ]);

    client(&mock).send_message(42, &long_text).await.unwrap();

    let requests = mock.requests();
    assert_eq!(requests.len(), 3);
    assert_eq!(
        requests[1].json_body()["text"].as_str().unwrap().len(),
        TEXT_CHUNK_SIZE
    );
    assert_eq!(requests[2].json_body()["text"], json!("A"));
}

#[tokio::test]
async fn a_reply_quotes_its_message_in_the_first_part_only() {
    let long_text = "A".repeat(TEXT_CHUNK_SIZE + 1);
    let mock = MockTelegram::start(vec![
        MockResponse::json_error(404, "Not Found: method not found"),
        MockResponse::json_ok(json!({ "message_id": 4 })),
        MockResponse::json_ok(json!({ "message_id": 5 })),
    ]);

    client(&mock)
        .send_message(Target::reply(42, 7), &long_text)
        .await
        .unwrap();

    let reply = json!({ "message_id": 7, "allow_sending_without_reply": true });
    let requests = mock.requests();
    assert_eq!(requests.len(), 3);
    assert_eq!(requests[0].json_body()["reply_parameters"], reply);
    assert_eq!(requests[1].json_body()["reply_parameters"], reply);
    assert_eq!(requests[1].json_body()["chat_id"], json!(42));
    assert!(requests[2].json_body().get("reply_parameters").is_none());
}

#[tokio::test]
async fn non_fallback_error_propagates_without_retry() {
    // "chat not found" matches no fallback marker: the error must surface,
    // and no sendMessage fallback request may be attempted.
    let mock = MockTelegram::start(vec![MockResponse::json_error(
        400,
        "Bad Request: chat not found",
    )]);

    let error = client(&mock).send_message(42, "hello").await.unwrap_err();

    assert!(error.to_string().contains("chat not found"), "{error}");
    let requests = mock.requests();
    assert_eq!(requests.len(), 1, "no fallback request expected");
    assert_eq!(requests[0].path, format!("/bot{TOKEN}/sendRichMessage"));
}

/// How many requests one text takes when Telegram refuses its rich form.
async fn requests_after_a_refusal(code: i64, description: &str) -> Vec<String> {
    let description = description.to_string();
    let mock = MockTelegram::start_with(move |request| {
        if request.path.ends_with("/sendRichMessage") {
            MockResponse::json(
                code as u16,
                json!({ "ok": false, "error_code": code, "description": description }),
            )
        } else {
            MockResponse::json_ok(json!({ "message_id": 2 }))
        }
    });
    let sent = client(&mock).send_message(42, "**Hi**").await;
    let paths: Vec<String> = mock
        .requests()
        .iter()
        .map(|request| request.path.rsplit('/').next().unwrap().to_string())
        .collect();
    assert_eq!(sent.is_ok(), paths.len() == 2, "{paths:?}");
    paths
}

#[tokio::test]
async fn reply_targets_and_unrelated_words_with_the_same_prefix_are_distinct() {
    // Synthetic descriptions containing a content marker as well as
    // the ambiguous prefix. Only an actual reply target stops fallback.
    for word in ["replace", "replicated"] {
        let error = format!("Bad Request: invalid rich text block ({word})");
        assert_eq!(
            requests_after_a_refusal(400, &error).await,
            ["sendRichMessage", "sendMessage"],
        );
    }
    for target in ["reply", "message to be replied", "replies"] {
        let error = format!("Bad Request: rich message unavailable for {target}");
        assert_eq!(
            requests_after_a_refusal(400, &error).await,
            ["sendRichMessage"]
        );
    }
}

/// Refusals of the content, in the words of the Bot API server (Client.cpp
/// and td's RichText.cpp and WebPageBlock.cpp) and of
/// core.telegram.org/method/messages.sendMessage, checked 2026-12-22.
#[tokio::test]
async fn a_refused_format_is_followed_by_a_plainer_one() {
    for (code, description) in [
        (404, "Not Found: method not found"),
        (400, "Bad Request: can't parse rich message JSON object"),
        (400, "Bad Request: MESSAGE_TOO_LONG"),
        (400, "Bad Request: message is too long"),
        (400, "Bad Request: ENTITIES_TOO_LONG"),
        (400, "Bad Request: ENTITY_BOUNDS_INVALID"),
        (400, "Bad Request: MESSAGE_EMPTY"),
        (400, "Bad Request: wrong HTTP URL specified"),
        (400, "Bad Request: failed to get HTTP URL content"),
        (400, "Bad Request: wrong type of the web page content"),
        (400, "Bad Request: rich text URL must be encoded in UTF-8"),
        (400, "Bad Request: unsupported rich text type"),
        (400, "Bad Request: block must be non-empty"),
        (400, "Bad Request: list must be non-empty"),
        (400, "Bad Request: invalid section heading size specified"),
        (
            400,
            "Bad Request: mathematical expression must be encoded in UTF-8",
        ),
        (400, "Bad Request: type \"table\" is unsupported"),
    ] {
        assert_eq!(
            requests_after_a_refusal(code, description).await,
            ["sendRichMessage", "sendMessage"],
            "{code} {description}"
        );
    }
}

/// The Bot API server reports missing rights and closed topics as HTTP 400
/// too (`fail_query_with_error` in its Client.cpp), so the status alone says
/// nothing about the content.
#[tokio::test]
async fn a_refusal_that_a_plainer_format_cannot_fix_is_final() {
    for (code, description) in [
        (400, "Bad Request: chat not found"),
        (400, "Bad Request: CHAT_WRITE_FORBIDDEN"),
        (400, "Bad Request: CHAT_ADMIN_REQUIRED"),
        (400, "Bad Request: CHAT_RESTRICTED"),
        (400, "Bad Request: CHAT_SEND_PLAIN_FORBIDDEN"),
        (400, "Bad Request: CHAT_SEND_MEDIA_FORBIDDEN"),
        (400, "Bad Request: CHAT_SEND_WEBPAGE_FORBIDDEN"),
        (
            400,
            "Bad Request: not enough rights to send rich messages to the chat",
        ),
        (400, "Bad Request: have no rights to send a message"),
        (400, "Bad Request: ALLOW_PAYMENT_REQUIRED_5"),
        (400, "Bad Request: TOPIC_CLOSED"),
        (400, "Bad Request: TOPIC_DELETED"),
        (400, "Bad Request: message thread not found"),
        (400, "Bad Request: message to be replied not found"),
        (400, "Bad Request: PEER_ID_INVALID"),
        (400, "Bad Request: CHANNEL_MONOFORUM_UNSUPPORTED"),
        (400, "Bad Request: USER_BANNED_IN_CHANNEL"),
        (400, "Bad Request: YOU_BLOCKED_USER"),
        (400, "Bad Request: SCHEDULE_TOO_MUCH"),
        (400, "Bad Request: something tellm has never seen"),
        (401, "Unauthorized"),
        (403, "Forbidden: bot was blocked by the user"),
        (403, "Forbidden: bot can't send rich messages"),
        (409, "Conflict: terminated by other getUpdates request"),
        (500, "Internal Server Error: can't parse rich message"),
        (502, "Bad Gateway"),
    ] {
        assert_eq!(
            requests_after_a_refusal(code, description).await,
            ["sendRichMessage"],
            "{code} {description}"
        );
    }
}

#[tokio::test]
async fn only_the_refused_part_of_a_long_text_goes_out_again() {
    let first = "a".repeat(31_000);
    let second = "b".repeat(5_000);
    let mock = MockTelegram::start_with(|request| {
        if request.path.ends_with("/sendRichMessage") && body_contains(&request.body, b"bbb") {
            MockResponse::json_error(400, "Bad Request: MESSAGE_TOO_LONG")
        } else {
            MockResponse::json_ok(json!({ "message_id": 2 }))
        }
    });

    client(&mock)
        .send_message(42, &format!("{first}\n{second}"))
        .await
        .unwrap();

    let sent: Vec<(String, usize, usize)> = mock
        .requests()
        .iter()
        .map(|request| {
            let body = request.json_body().to_string();
            let method = request.path.rsplit('/').next().unwrap().to_string();
            (
                method,
                body.matches("aa").count(),
                body.matches("bb").count(),
            )
        })
        .collect();
    assert_eq!(
        sent,
        [
            ("sendRichMessage".to_string(), 15_500, 0),
            ("sendRichMessage".to_string(), 0, 2_500),
            ("sendMessage".to_string(), 0, 1_950),
            ("sendMessage".to_string(), 0, 550),
        ]
    );
}

#[tokio::test]
async fn html_refused_for_its_content_goes_out_as_plain_text() {
    let mock = MockTelegram::start_with(|request| {
        if request.path.ends_with("/sendRichMessage") {
            MockResponse::json_error(404, "Not Found: method not found")
        } else if request.json_body()["parse_mode"] == "HTML" {
            MockResponse::json_error(400, "Bad Request: ENTITIES_TOO_LONG")
        } else {
            MockResponse::json_ok(json!({ "message_id": 2 }))
        }
    });

    client(&mock).send_message(42, "**Hi**").await.unwrap();

    assert_eq!(mock.requests()[2].json_body()["text"], "**Hi**");
}

#[tokio::test]
async fn send_chat_action_posts_typing() {
    let mock = MockTelegram::start(vec![MockResponse::json_ok(json!(true))]);

    client(&mock).send_chat_action(42).await.unwrap();

    assert_eq!(
        mock.requests()[0].json_body(),
        json!({ "chat_id": 42, "action": "typing" })
    );
}

#[tokio::test]
async fn model_picker_sends_a_button_per_model_with_the_current_one_checked() {
    let mock = MockTelegram::start(vec![MockResponse::json_ok(json!({ "message_id": 7 }))]);
    let models = vec![
        "claude".to_string(),
        "gemini".to_string(),
        "openai".to_string(),
        "x".repeat(60),
    ];

    client(&mock)
        .send_model_picker(42, "Choose a model:", &models, Some("gemini"))
        .await
        .unwrap();

    let button =
        |text: &str, key: &str| json!({ "text": text, "callback_data": format!("/model {key}") });
    let requests = mock.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].path, format!("/bot{TOKEN}/sendMessage"));
    assert_eq!(
        requests[0].json_body(),
        json!({
            "chat_id": 42,
            "text": "Choose a model:",
            "link_preview_options": { "is_disabled": true },
            "reply_markup": {
                "inline_keyboard": [
                    [button("claude", "claude"), button("✓ gemini", "gemini")],
                    [button("openai", "openai")]
                ]
            }
        }),
        "a key too long for a button's data is left out"
    );
}

#[tokio::test]
async fn a_button_press_is_answered_with_a_short_text() {
    let mock = MockTelegram::start(vec![
        MockResponse::json_ok(json!(true)),
        MockResponse::json_ok(json!(true)),
    ]);

    client(&mock)
        .answer_button("q1", None, false)
        .await
        .unwrap();
    client(&mock)
        .answer_button("q2", Some(&"a".repeat(250)), true)
        .await
        .unwrap();

    let requests = mock.requests();
    assert_eq!(requests[0].path, format!("/bot{TOKEN}/answerCallbackQuery"));
    assert_eq!(
        requests[0].json_body(),
        json!({ "callback_query_id": "q1" })
    );
    let body = requests[1].json_body();
    assert_eq!(body["show_alert"], json!(true));
    assert_eq!(body["text"].as_str().unwrap().chars().count(), 200);
    assert!(body["text"].as_str().unwrap().ends_with('…'));
}

#[tokio::test]
async fn empty_model_picker_is_rejected_without_an_http_request() {
    let mock = MockTelegram::start(Vec::new());

    let error = client(&mock)
        .send_model_picker(42, "Choose a model:", &[], None)
        .await
        .unwrap_err();

    assert!(matches!(error, TelegramError::EmptyModelPicker));
    assert!(mock.requests().is_empty());
}

#[tokio::test]
async fn a_prompt_opens_the_reply_interface_for_the_asker() {
    let mock = MockTelegram::start(vec![
        MockResponse::json_ok(json!({ "message_id": 8 })),
        MockResponse::json_ok(json!({ "message_id": 9 })),
        MockResponse::json_error(400, "reply markup rejected"),
        MockResponse::json_ok(json!({ "message_id": 10 })),
    ]);

    client(&mock)
        .send_prompt(42, "Reply with a fact.", "A fact to remember", &[])
        .await
        .unwrap();
    client(&mock)
        .send_prompt(
            Target::reply(-5, 7),
            "Reply with a fact.",
            &"x".repeat(70),
            &[],
        )
        .await
        .unwrap();
    client(&mock)
        .send_prompt(42, "Reply with a fact.", "A fact", &[])
        .await
        .unwrap();

    let requests = mock.requests();
    assert_eq!(requests.len(), 4);
    assert_eq!(requests[0].path, format!("/bot{TOKEN}/sendMessage"));
    assert_eq!(
        requests[0].json_body(),
        json!({
            "chat_id": 42,
            "text": "Reply with a fact.",
            "link_preview_options": { "is_disabled": true },
            "reply_markup": {
                "force_reply": true,
                "input_field_placeholder": "A fact to remember"
            }
        }),
        "a direct chat has only the asker"
    );
    let group = requests[1].json_body();
    assert_eq!(group["reply_markup"]["selective"], json!(true));
    assert_eq!(
        group["reply_parameters"],
        json!({ "message_id": 7, "allow_sending_without_reply": true })
    );
    assert_eq!(
        group["reply_markup"]["input_field_placeholder"]
            .as_str()
            .unwrap()
            .chars()
            .count(),
        64
    );
    assert_eq!(
        requests[3].path,
        format!("/bot{TOKEN}/sendRichMessage"),
        "a refused prompt goes out as a normal message"
    );
}

#[tokio::test]
async fn a_prompt_with_buttons_asks_through_its_inline_keyboard() {
    let mock = MockTelegram::start(vec![
        MockResponse::json_ok(json!({ "message_id": 8 })),
        MockResponse::json_error(400, "force_reply not allowed here"),
        MockResponse::json_ok(json!({ "message_id": 9 })),
    ]);
    let clear = vec![vec![Button {
        label: "Clear role".to_string(),
        data: "/role clear".to_string(),
    }]];

    client(&mock)
        .send_prompt(42, "Role: terse.", "The new role", &clear)
        .await
        .unwrap();
    client(&mock)
        .send_prompt(42, "Role: terse.", "The new role", &clear)
        .await
        .unwrap();

    let requests = mock.requests();
    assert_eq!(requests.len(), 3);
    assert_eq!(
        requests[0].json_body()["reply_markup"],
        json!({
            "inline_keyboard": [[{ "text": "Clear role", "callback_data": "/role clear" }]],
            "force_reply": true
        })
    );
    assert_eq!(
        requests[2].json_body()["reply_markup"],
        json!({ "force_reply": true, "input_field_placeholder": "The new role" }),
        "refused, the prompt goes out without its buttons"
    );
}

#[tokio::test]
async fn rejected_model_keyboard_falls_back_to_text_commands() {
    let mock = MockTelegram::start(vec![
        MockResponse::json_error(400, "keyboard rejected"),
        MockResponse::json_ok(json!({ "message_id": 8 })),
    ]);
    let models = vec!["claude".to_string(), "openai".to_string()];

    client(&mock)
        .send_model_picker(42, "Choose a model:", &models, None)
        .await
        .unwrap();

    let requests = mock.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].path, format!("/bot{TOKEN}/sendMessage"));
    assert_eq!(requests[1].path, format!("/bot{TOKEN}/sendRichMessage"));
    assert_eq!(
        requests[1].json_body()["rich_message"]["blocks"],
        json!([
            { "type": "paragraph", "text": "Choose a model:" },
            { "type": "list", "items": [
                { "blocks": [{ "type": "paragraph", "text": "/model claude" }] },
                { "blocks": [{ "type": "paragraph", "text": "/model openai" }] },
            ] },
        ])
    );
}

#[tokio::test]
async fn send_buttons_returns_the_sent_message_id_and_none_on_text_fallback() {
    let mock = MockTelegram::start(vec![
        MockResponse::json_ok(json!({ "message_id": 30 })),
        MockResponse::json_error(400, "keyboard rejected"),
        MockResponse::json_ok(json!({ "message_id": 31 })),
    ]);
    let rows = vec![vec![Button {
        label: "Chat".to_string(),
        data: "/mode chat".to_string(),
    }]];

    let message_id = client(&mock)
        .send_buttons(42, "Pick a mode:", &rows)
        .await
        .unwrap();
    assert_eq!(message_id, Some(30));

    let fallback = client(&mock)
        .send_buttons(42, "Pick a mode:", &rows)
        .await
        .unwrap();
    assert_eq!(
        fallback, None,
        "a text-only fallback has no active keyboard"
    );
}

#[tokio::test]
async fn send_buttons_with_fallback_uses_custom_text_without_listing_button_data() {
    let mock = MockTelegram::start(vec![
        MockResponse::json_error(400, "keyboard rejected"),
        MockResponse::json_ok(json!({ "message_id": 32 })),
    ]);
    let rows = vec![vec![
        Button {
            label: "Summarize".to_string(),
            data: "/summary".to_string(),
        },
        Button {
            label: "Keep going".to_string(),
            data: "/summary later".to_string(),
        },
    ]];

    let result = client(&mock)
        .send_buttons_with_fallback(
            42,
            "Offer text",
            &rows,
            "Custom fallback without slash-later.",
        )
        .await
        .unwrap();

    assert_eq!(result, None);
    let requests = mock.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[1].path, format!("/bot{TOKEN}/sendRichMessage"));
    assert_eq!(
        requests[1].json_body()["rich_message"]["blocks"],
        json!([{ "type": "paragraph", "text": "Custom fallback without slash-later." }])
    );
}

#[tokio::test]
async fn stalled_api_request_times_out_instead_of_hanging() {
    let mock = MockTelegram::start_stalled();

    let error = timeout(
        Duration::from_secs(2),
        short_timeout_client(&mock).send_chat_action(42),
    )
    .await
    .expect("client future should complete within test timeout")
    .unwrap_err();

    assert!(matches!(error, TelegramError::Http(_)), "{error}");
    let rendered = error.to_string();
    assert!(!rendered.contains(TOKEN), "token leaked in: {rendered}");
    assert!(
        !rendered.contains(&format!("/bot{TOKEN}/sendChatAction")),
        "token-bearing URL leaked in: {rendered}"
    );
    assert_eq!(
        mock.requests()[0].path,
        format!("/bot{TOKEN}/sendChatAction")
    );
}

#[tokio::test]
async fn telegram_api_error_body_cannot_echo_the_bot_token() {
    let mock = MockTelegram::start(vec![MockResponse::json_error(
        500,
        &format!(
            "upstream failed at {}/bot{TOKEN}/getMe",
            "https://api.telegram.org"
        ),
    )]);

    let error = client(&mock).get_me().await.unwrap_err();
    let rendered = error.to_string();

    assert!(!rendered.contains(TOKEN), "token leaked in: {rendered}");
    assert!(
        !rendered.contains(&format!("/bot{TOKEN}/getMe")),
        "token-bearing URL leaked in: {rendered}"
    );
    assert!(rendered.contains("[REDACTED]"), "{rendered}");
}

#[tokio::test]
async fn get_file_bytes_fetches_file_path_from_file_base_url() {
    let mock = MockTelegram::start(vec![
        MockResponse::json_ok(json!({
            "file_id": "file-1",
            "file_path": "photos/photo.jpg"
        })),
        MockResponse::bytes(200, "application/octet-stream", b"image-bytes".to_vec()),
    ]);

    let bytes = client(&mock).get_file_bytes("file-1", 1024).await.unwrap();

    assert_eq!(bytes, b"image-bytes");
    let requests = mock.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].method, "POST");
    assert_eq!(requests[0].path, format!("/bot{TOKEN}/getFile"));
    assert_eq!(requests[0].json_body(), json!({ "file_id": "file-1" }));
    assert_eq!(requests[1].method, "GET");
    assert_eq!(
        requests[1].path,
        format!("/file/bot{TOKEN}/photos/photo.jpg")
    );
}

#[tokio::test]
async fn get_file_bytes_rejects_declared_oversize_before_buffering() {
    let mock = MockTelegram::start(vec![
        MockResponse::json_ok(json!({
            "file_id": "file-1",
            "file_path": "documents/large.bin"
        })),
        MockResponse::bytes(200, "application/octet-stream", b"too-large".to_vec()),
    ]);

    let error = client(&mock).get_file_bytes("file-1", 4).await.unwrap_err();

    assert!(matches!(
        error,
        TelegramError::FileTooLarge {
            size: 9,
            max_bytes: 4
        }
    ));
}

#[tokio::test]
async fn get_file_bytes_stops_an_unknown_length_body_at_the_limit() {
    let mock = MockTelegram::start(vec![
        MockResponse::json_ok(json!({
            "file_id": "file-1",
            "file_path": "documents/chunked.bin"
        })),
        MockResponse::bytes_without_content_length(
            200,
            "application/octet-stream",
            b"too-large".to_vec(),
        ),
    ]);

    let error = client(&mock).get_file_bytes("file-1", 4).await.unwrap_err();

    assert!(matches!(
        error,
        TelegramError::FileTooLarge {
            size: 9,
            max_bytes: 4
        }
    ));
}

#[tokio::test]
async fn an_edit_replaces_text_and_buttons_literally_and_accepts_no_change() {
    let mock = MockTelegram::start(vec![
        MockResponse::json_ok(json!({ "message_id": 6 })),
        MockResponse::json_error(
            400,
            "Bad Request: message is not modified: specified new message content \
             and reply markup are exactly the same",
        ),
        MockResponse::json_error(400, "Bad Request: message to edit not found"),
    ]);
    let rows = [vec![Button {
        label: "Stop".into(),
        data: "/council stop 1".into(),
    }]];
    let telegram = client(&mock);
    telegram
        .edit_plain_message(-100, 6, "**2** of <3>", &rows)
        .await
        .unwrap();
    telegram
        .edit_plain_message(-100, 6, "same", &[])
        .await
        .unwrap();
    let gone = telegram.edit_plain_message(-100, 6, "late", &[]).await;
    assert!(matches!(gone, Err(TelegramError::Api { code: 400, .. })));

    let requests = mock.requests();
    assert_eq!(requests[0].path, format!("/bot{TOKEN}/editMessageText"));
    assert_eq!(
        requests[0].json_body(),
        json!({
            "chat_id": -100,
            "message_id": 6,
            "text": "**2** of <3>",
            "link_preview_options": { "is_disabled": true },
            "reply_markup": { "inline_keyboard": [
                [{ "text": "Stop", "callback_data": "/council stop 1" }]
            ]},
        })
    );
    let none = json!({ "inline_keyboard": [] });
    assert_eq!(requests[1].json_body()["reply_markup"], none);
}

#[tokio::test]
async fn text_document_upload_preserves_utf8_reply_and_topic() {
    let mock = MockTelegram::start(vec![MockResponse::json_ok(json!({ "message_id": 6 }))]);
    let text = "Отговор A\n\n<tg-button> & **plain text**";
    client(&mock)
        .in_topic(-100, 55)
        .send_text_document(Target::reply(-100, 12), "answers.txt", text.to_owned())
        .await
        .unwrap();
    let requests = mock.requests();
    assert_eq!(requests.len(), 1);
    let req = &requests[0];
    assert_eq!(req.path, format!("/bot{TOKEN}/sendDocument"));
    let body = std::str::from_utf8(&req.body).unwrap();
    assert!(body.contains("name=\"document\"; filename=\"answers.txt\""));
    assert!(body.contains("Content-Type: text/plain"));
    assert!(body.contains("name=\"message_thread_id\"\r\n\r\n55"));
    assert!(body.contains("name=\"reply_parameters\""));
    assert!(body.contains("\"message_id\":12"));
    assert!(body.contains(text));
}

#[tokio::test]
async fn send_photo_preserves_supported_media_types_in_multipart_body() {
    let mock = MockTelegram::start(vec![
        MockResponse::json_ok(json!({ "message_id": 6 })),
        MockResponse::json_ok(json!({ "message_id": 7 })),
        MockResponse::json_ok(json!({ "message_id": 8 })),
    ]);
    let cases = [
        ("image/png", "image.png", b"PNGDATA".as_slice()),
        ("image/jpeg", "image.jpg", b"JPEGDATA".as_slice()),
        ("image/webp", "image.webp", b"WEBPDATA".as_slice()),
    ];

    for (media_type, _, bytes) in cases {
        client(&mock)
            .send_photo(42, bytes.to_vec(), media_type)
            .await
            .unwrap();
    }

    let requests = mock.requests();
    assert_eq!(requests.len(), cases.len());
    for (request, (media_type, filename, bytes)) in requests.iter().zip(cases) {
        assert_eq!(request.path, format!("/bot{TOKEN}/sendPhoto"));
        assert!(
            request
                .header("content-type")
                .unwrap()
                .starts_with("multipart/form-data; boundary=")
        );
        assert!(body_contains(
            &request.body,
            b"Content-Disposition: form-data; name=\"chat_id\""
        ));
        assert!(body_contains(
            &request.body,
            format!("Content-Disposition: form-data; name=\"photo\"; filename=\"{filename}\"")
                .as_bytes()
        ));
        assert!(body_contains(
            &request.body,
            format!("Content-Type: {media_type}").as_bytes()
        ));
        assert!(body_contains(&request.body, bytes));
    }
}

#[tokio::test]
async fn send_photo_rejects_unsupported_media_type_without_an_http_request() {
    let mock = MockTelegram::start(Vec::new());

    let error = client(&mock)
        .send_photo(42, b"GIFDATA".to_vec(), "image/gif")
        .await
        .unwrap_err();

    assert!(matches!(error, TelegramError::UnsupportedPhotoMediaType));
    assert!(mock.requests().is_empty());
}

#[tokio::test]
async fn non_2xx_error_parses_structured_description_and_redacts_token() {
    let mock = MockTelegram::start(vec![
        MockResponse::json(
            400,
            json!({
                "ok": false,
                "error_code": 400,
                "description": format!("Bad Request: can't parse entities at /bot{TOKEN}/sendMessage")
            }),
        ),
        MockResponse::json_ok(json!({ "message_id": 10 })),
    ]);

    // Real Telegram returns HTTP 400 (not HTTP 200) for parse errors.
    let mock_400_rich = MockTelegram::start(vec![
        MockResponse::json(
            400,
            json!({
                "ok": false,
                "error_code": 400,
                "description": format!("Bad Request: failed to parse rich message (/bot{TOKEN})")
            }),
        ),
        MockResponse::json_ok(json!({ "message_id": 11 })),
    ]);
    client(&mock_400_rich)
        .send_message(42, "**hi**")
        .await
        .unwrap();
    assert_eq!(mock_400_rich.requests().len(), 2);

    // Non-2xx 400 non-fallback error should expose the parsed Telegram description
    // cleanly (not raw JSON prefixed with "HTTP status from ...") and redact token.
    let mock_err = MockTelegram::start(vec![MockResponse::json(
        400,
        json!({
            "ok": false,
            "error_code": 400,
            "description": format!("Bad Request: chat not found /bot{TOKEN}/sendRichMessage")
        }),
    )]);
    let err = client(&mock_err).send_message(42, "hi").await.unwrap_err();
    let rendered = err.to_string();
    assert!(
        rendered.contains("telegram api error 400: Bad Request: chat not found"),
        "expected structured parsed description, got: {rendered}"
    );
    assert!(!rendered.contains("HTTP status from"), "{rendered}");
    assert!(!rendered.contains(TOKEN), "{rendered}");
    assert!(rendered.contains("[REDACTED]"), "{rendered}");
    drop(mock);
}

#[tokio::test]
async fn multipart_text_retries_only_rate_limited_second_part_preserving_topic_and_reply() {
    let long_text = format!("{}\n{}", "A".repeat(32_000), "B".repeat(200));
    let mock = MockTelegram::start(vec![
        MockResponse::json_ok(json!({ "message_id": 1 })),
        MockResponse::json(
            429,
            json!({
                "ok": false,
                "error_code": 429,
                "description": "Too Many Requests: retry after 1",
                "parameters": { "retry_after": 1 }
            }),
        ),
        MockResponse::json_ok(json!({ "message_id": 2 })),
    ]);

    client(&mock)
        .in_topic(-100, 77)
        .send_message(Target::reply(-100, 9), &long_text)
        .await
        .unwrap();

    let requests = mock.requests();
    assert_eq!(
        requests.len(),
        3,
        "part 1 once, part 2 once (429) + one retry; no fallback"
    );
    assert!(
        requests
            .iter()
            .all(|req| req.path == format!("/bot{TOKEN}/sendRichMessage")),
        "429 must never fall back to sendMessage"
    );
    assert_eq!(requests[0].json_body()["message_thread_id"], json!(77));
    assert_eq!(
        requests[0].json_body()["reply_parameters"]["message_id"],
        json!(9)
    );
    assert_eq!(requests[1].json_body()["message_thread_id"], json!(77));
    assert!(requests[1].json_body().get("reply_parameters").is_none());
    assert_eq!(requests[2].json_body(), requests[1].json_body());
}

#[tokio::test]
async fn send_photo_retries_on_429_and_preserves_topic_and_bytes() {
    let mock = MockTelegram::start(vec![
        MockResponse::json(
            429,
            json!({
                "ok": false,
                "error_code": 429,
                "description": "Too Many Requests: retry after 1",
                "parameters": { "retry_after": 1 }
            }),
        ),
        MockResponse::json_ok(json!({ "message_id": 5 })),
    ]);

    client(&mock)
        .in_topic(-100, 55)
        .send_photo(Target::reply(-100, 12), b"PNGDATA".to_vec(), "image/png")
        .await
        .unwrap();

    let requests = mock.requests();
    assert_eq!(requests.len(), 2);
    for req in &requests {
        assert_eq!(req.path, format!("/bot{TOKEN}/sendPhoto"));
        assert!(body_contains(&req.body, b"name=\"message_thread_id\""));
        assert!(body_contains(&req.body, b"55"));
        assert!(body_contains(&req.body, b"PNGDATA"));
    }
}

#[tokio::test]
async fn long_server_wait_fails_without_sleeping_or_falling_back() {
    let mock = MockTelegram::start(vec![MockResponse::json(
        429,
        json!({
            "ok": false,
            "error_code": 429,
            "description": "Too Many Requests: retry after 3600",
            "parameters": { "retry_after": 3600 }
        }),
    )]);

    let result = timeout(
        Duration::from_millis(500),
        client(&mock).send_message(42, "hello"),
    )
    .await
    .expect("long retry_after must fail promptly instead of sleeping");
    let err = result.unwrap_err();
    assert!(err.to_string().contains("429"), "{err}");
    assert_eq!(mock.requests().len(), 1, "no retry and no fallback");
}

#[tokio::test]
async fn buttons_and_prompts_do_not_fall_back_on_5xx_429_or_timeout() {
    let rows = vec![vec![Button {
        label: "A".to_string(),
        data: "/new".to_string(),
    }]];

    // 502 on send_buttons_with_fallback must NOT send fallback text.
    let mock_502 = MockTelegram::start(vec![MockResponse::bytes(502, "text/html", b"Bad Gateway")]);
    let err = client(&mock_502)
        .send_buttons_with_fallback(42, "Offer", &rows, "Fallback")
        .await
        .unwrap_err();
    assert!(err.to_string().contains("502"), "{err}");
    assert_eq!(
        mock_502.requests().len(),
        1,
        "ambiguous 5xx must never trigger an immediate fallback send"
    );

    // Timeout on send_buttons_with_fallback must NOT send fallback text.
    let mock_stalled = MockTelegram::start_stalled();
    let err = timeout(
        Duration::from_secs(2),
        short_timeout_client(&mock_stalled)
            .send_buttons_with_fallback(42, "Offer", &rows, "Fallback"),
    )
    .await
    .unwrap()
    .unwrap_err();
    assert!(matches!(err, TelegramError::Http(_)), "{err}");
    assert_eq!(
        mock_stalled.requests().len(),
        1,
        "ambiguous timeout must never trigger an immediate fallback send"
    );

    // 500 on send_prompt must NOT send fallback text.
    let mock_prompt = MockTelegram::start(vec![MockResponse::bytes(500, "text/plain", b"err")]);
    let err = client(&mock_prompt)
        .send_prompt(42, "Reply:", "placeholder", &rows)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("500"), "{err}");
    assert_eq!(
        mock_prompt.requests().len(),
        1,
        "ambiguous 5xx on prompt must never trigger fallback sends"
    );
}

#[tokio::test]
async fn flood_retry_wait_is_cancellable_and_uncertain_failures_are_marked() {
    let mock = MockTelegram::start(vec![MockResponse::json(
        429,
        json!({
            "ok": false,
            "error_code": 429,
            "description": "Too Many Requests: retry after 10",
            "parameters": { "retry_after": 10 }
        }),
    )]);
    let tg = client(&mock);
    let task = tokio::spawn(async move { tg.send_message(42, "hello").await });
    timeout(Duration::from_secs(1), async {
        while mock.requests().is_empty() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("first attempt should arrive");
    task.abort();
    assert!(
        timeout(Duration::from_millis(500), task)
            .await
            .expect("aborted flood wait must terminate immediately")
            .unwrap_err()
            .is_cancelled()
    );
    assert_eq!(mock.requests().len(), 1, "no retry after cancellation");

    let mock_503 = MockTelegram::start(vec![MockResponse::bytes(
        503,
        "text/plain",
        b"upstream unavailable",
    )]);
    let err_503 = client(&mock_503)
        .send_message(42, "hello")
        .await
        .unwrap_err();
    assert!(err_503.is_uncertain_delivery(), "{err_503}");
    assert_eq!(mock_503.requests().len(), 1);

    let mock_400 = MockTelegram::start(vec![MockResponse::json(
        400,
        json!({ "ok": false, "error_code": 400, "description": "Bad Request: chat not found" }),
    )]);
    let err_400 = client(&mock_400)
        .send_message(42, "hello")
        .await
        .unwrap_err();
    assert!(!err_400.is_uncertain_delivery(), "{err_400}");
}

#[tokio::test]
async fn get_updates_classifies_unauthorized_conflicts_and_flood_control() {
    let mock = MockTelegram::start(vec![
        MockResponse::json(
            401,
            json!({ "ok": false, "error_code": 401, "description": "Unauthorized" }),
        ),
        MockResponse::json(
            409,
            json!({
                "ok": false,
                "error_code": 409,
                "description": "Conflict: terminated by other getUpdates request; make sure that only one bot instance is running"
            }),
        ),
        MockResponse::json(
            409,
            json!({
                "ok": false,
                "error_code": 409,
                "description": "Conflict: can't use getUpdates method while webhook is active; use deleteWebhook to delete the webhook first"
            }),
        ),
        MockResponse::json(
            409,
            json!({ "ok": false, "error_code": 409, "description": "Conflict: generic" }),
        ),
        MockResponse::json(
            429,
            json!({
                "ok": false,
                "error_code": 429,
                "description": "Too Many Requests: retry after 9",
                "parameters": { "retry_after": 9 }
            }),
        ),
    ]);
    let tg = client(&mock);

    let err_401 = tg.get_updates(0, 5).await.unwrap_err();
    assert!(err_401.is_unauthorized(), "{err_401}");

    let err_poller = tg.get_updates(0, 5).await.unwrap_err();
    assert_eq!(err_poller.poll_conflict(), Some(PollConflict::OtherPoller));

    let err_webhook = tg.get_updates(0, 5).await.unwrap_err();
    assert_eq!(err_webhook.poll_conflict(), Some(PollConflict::Webhook));

    let err_unknown = tg.get_updates(0, 5).await.unwrap_err();
    assert_eq!(err_unknown.poll_conflict(), Some(PollConflict::Unknown));

    let err_429 = tg.get_updates(0, 5).await.unwrap_err();
    assert!(err_429.is_rate_limited(), "{err_429}");
    assert_eq!(err_429.retry_after(), Some(Duration::from_secs(9)));
}

#[tokio::test]
async fn markup_fallback_requires_explicit_markup_error_on_http_400() {
    let rows = vec![vec![Button {
        label: "A".to_string(),
        data: "/new".to_string(),
    }]];

    // Non-markup HTTP 400 errors (including ones not on any denylist) must
    // surface directly without falling back to a plain send.
    for description in [
        "Bad Request: PEER_ID_INVALID",
        "Bad Request: topic is closed",
        "Bad Request: BUSINESS_CONNECTION_INVALID",
    ] {
        let mock_buttons = MockTelegram::start(vec![
            MockResponse::json(
                400,
                json!({
                    "ok": false,
                    "error_code": 400,
                    "description": description,
                }),
            ),
            // If fallback wrongly fires, this response would let it succeed.
            MockResponse::json_ok(json!({ "message_id": 99 })),
        ]);
        let err = client(&mock_buttons)
            .send_buttons_with_fallback(42, "Offer", &rows, "Fallback")
            .await
            .expect_err("non-markup 400 must not fall back on send_buttons");
        assert!(err.to_string().contains(description), "{err}");
        assert_eq!(
            mock_buttons.requests().len(),
            1,
            "non-markup 400 ({description}) must not fall back on send_buttons"
        );

        let mock_prompt = MockTelegram::start(vec![
            MockResponse::json(
                400,
                json!({
                    "ok": false,
                    "error_code": 400,
                    "description": description,
                }),
            ),
            MockResponse::json_ok(json!({ "message_id": 100 })),
            MockResponse::json_ok(json!({ "message_id": 101 })),
        ]);
        let err = client(&mock_prompt)
            .send_prompt(42, "Reply:", "placeholder", &rows)
            .await
            .expect_err("non-markup 400 must not fall back on send_prompt");
        assert!(err.to_string().contains(description), "{err}");
        assert_eq!(
            mock_prompt.requests().len(),
            1,
            "non-markup 400 ({description}) must not fall back on send_prompt"
        );
    }

    // Genuine markup HTTP 400 errors must still fall back cleanly.
    for description in [
        "Bad Request: BUTTON_DATA_INVALID",
        "Bad Request: REPLY_MARKUP_INVALID",
        "Bad Request: can't parse reply keyboard markup JSON object",
    ] {
        let mock = MockTelegram::start(vec![
            MockResponse::json(
                400,
                json!({
                    "ok": false,
                    "error_code": 400,
                    "description": description,
                }),
            ),
            MockResponse::json_ok(json!({ "message_id": 50 })),
        ]);
        let res = client(&mock)
            .send_buttons_with_fallback(42, "Offer", &rows, "Fallback")
            .await
            .unwrap();
        assert_eq!(res, None, "genuine markup error ({description}) fell back");
        assert_eq!(mock.requests().len(), 2);
    }
}

#[tokio::test]
async fn send_message_marks_later_chunk_failure_as_partial_delivery_without_replaying_earlier_chunk()
 {
    let long_text = format!("{}\n{}", "A".repeat(TEXT_CHUNK_SIZE - 10), "B".repeat(200));
    let mock = MockTelegram::start(vec![
        MockResponse::json_error(404, "Not Found: method not found"),
        MockResponse::json_ok(json!({ "message_id": 1 })),
        MockResponse::bytes(502, "text/html", b"Bad Gateway"),
    ]);

    let err = client(&mock)
        .send_message(42, &long_text)
        .await
        .unwrap_err();

    assert!(err.is_partial_delivery(), "{err}");
    assert!(err.is_uncertain_delivery(), "{err}");
    let requests = mock.requests();
    let paths: Vec<&str> = requests.iter().map(|r| r.path.as_str()).collect();
    assert_eq!(
        paths,
        vec![
            format!("/bot{TOKEN}/sendRichMessage"),
            format!("/bot{TOKEN}/sendMessage"),
            format!("/bot{TOKEN}/sendMessage"),
        ]
    );
}

#[tokio::test]
async fn retry_cancel_suppresses_sleeping_flood_retry_immediately() {
    let mock = MockTelegram::start(vec![
        MockResponse::json(
            429,
            json!({
                "ok": false,
                "error_code": 429,
                "description": "Too Many Requests: retry after 15",
                "parameters": { "retry_after": 15 }
            }),
        ),
        MockResponse::json_ok(json!({ "message_id": 2 })),
    ]);
    let (cancel_tx, cancel_rx) = tokio::sync::watch::channel(0_u64);
    let tg = client(&mock).with_retry_cancel(cancel_rx);
    let task = tokio::spawn(async move { tg.send_message(42, "hello").await });

    timeout(Duration::from_secs(1), async {
        while mock.requests().is_empty() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("first attempt should arrive");

    cancel_tx.send_modify(|epoch| *epoch += 1);

    let err = timeout(Duration::from_secs(1), task)
        .await
        .expect("suppressed retry must wake immediately")
        .unwrap()
        .unwrap_err();
    assert!(err.is_retry_suppressed(), "{err}");
    assert_eq!(
        mock.requests().len(),
        1,
        "retry must not be sent after suppression"
    );
}
