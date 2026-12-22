use serde_json::{Value, json};
use tellm_anthropic::{cited_sources, research_as_text, without_thinking_blocks};
use tellm_core::{research, shared};

fn user(text: &str) -> Value {
    json!({ "role": "user", "content": [{ "type": "text", "text": text }] })
}

fn assistant(content: Value) -> Value {
    json!({ "role": "assistant", "content": content })
}

fn thinking(text: &str) -> Value {
    json!({ "type": "thinking", "thinking": text, "signature": "opaque-signature" })
}

fn text(text: &str) -> Value {
    json!({ "type": "text", "text": text })
}

#[test]
fn removes_every_thinking_block_and_keeps_the_rest_verbatim() {
    let search_use = json!({
        "type": "server_tool_use",
        "id": "srvtoolu_1",
        "name": "web_search",
        "input": { "query": "latest" }
    });
    let search_result = json!({
        "type": "web_search_tool_result",
        "tool_use_id": "srvtoolu_1",
        "content": [
            {
                "type": "web_search_result",
                "url": "https://example.com/latest",
                "title": "Latest",
                "encrypted_content": "must-stay-verbatim"
            }
        ]
    });
    let turn = shared(vec![
        user("What changed?"),
        assistant(json!([
            thinking("Plan the search."),
            search_use.clone(),
            search_result.clone(),
            { "type": "redacted_thinking", "data": "opaque-ciphertext" },
            thinking(""),
            text("Here is what changed.")
        ])),
    ]);

    let rewritten = without_thinking_blocks(turn);

    assert_eq!(
        rewritten,
        shared(vec![
            user("What changed?"),
            assistant(json!([
                search_use,
                search_result,
                text("Here is what changed.")
            ])),
        ]),
        "thinking goes as a whole; search state must stay verbatim"
    );
}

/// A message can hold a whole file, so one that doesn't change isn't copied.
#[test]
fn messages_that_do_not_change_stay_shared() {
    let turn = shared(vec![
        user("a long file"),
        assistant(json!([thinking("plan"), tool_use("toolu_1", "EUR to BGN")])),
        tool_results(&[("toolu_1", "1.95583.")]),
        assistant(json!([text("It's 1.95583.")])),
    ]);

    for rewritten in [
        without_thinking_blocks(turn.clone()),
        research_as_text(turn.clone()),
    ] {
        assert!(std::sync::Arc::ptr_eq(&rewritten[0], &turn[0]));
    }
    assert_eq!(turn[1]["content"][0]["type"], "thinking", "still as stored");
}

#[test]
fn turn_without_thinking_is_returned_unchanged() {
    let turn = shared(vec![user("Hi"), assistant(json!([text("Hello.")]))]);

    assert_eq!(without_thinking_blocks(turn.clone()), turn);
}

#[test]
fn paused_assistant_message_with_only_thinking_is_removed_from_the_turn() {
    let turn = shared(vec![
        user("Search for it."),
        assistant(json!([thinking("Still working.")])),
        assistant(json!([thinking("Done."), text("Final answer.")])),
    ]);

    assert_eq!(
        without_thinking_blocks(turn),
        shared(vec![
            user("Search for it."),
            assistant(json!([text("Final answer.")])),
        ])
    );
}

#[test]
fn turn_whose_reply_was_only_thinking_is_dropped_whole() {
    let turn = shared(vec![
        user("Hard question."),
        assistant(json!([thinking("Cut off mid-thought.")])),
    ]);

    assert!(
        without_thinking_blocks(turn).is_empty(),
        "a question must not be kept without its answer"
    );
}

#[test]
fn items_of_unknown_shape_pass_through() {
    let turn = shared(vec![
        json!({ "turn": 1, "marker": "opaque" }),
        json!({ "role": "assistant", "content": "plain string content" }),
        assistant(json!([])),
    ]);

    assert_eq!(without_thinking_blocks(turn.clone()), turn);
}

fn tool_use(id: &str, brief: &str) -> Value {
    json!({ "type": "tool_use", "id": id, "name": "research", "input": { "brief": brief } })
}

fn tool_results(results: &[(&str, &str)]) -> Value {
    let content: Vec<Value> = results
        .iter()
        .map(|(id, output)| json!({ "type": "tool_result", "tool_use_id": id, "content": output }))
        .collect();
    json!({ "role": "user", "content": content })
}

#[test]
fn research_as_text_keeps_the_facts_and_the_alternation() {
    let turn = shared(vec![
        user("rate?"),
        assistant(json!([
            thinking("plan"),
            tool_use("toolu_1", "EUR to BGN"),
            tool_use("toolu_2", "BGN history")
        ])),
        tool_results(&[("toolu_1", "1.95583."), ("toolu_2", "Pegged since 1999.")]),
        assistant(json!([thinking("more"), tool_use("toolu_3", "ECB note")])),
        tool_results(&[("toolu_3", "Unchanged.")]),
        assistant(json!([thinking("done"), text("It's 1.95583.")])),
    ]);

    let rewritten = research_as_text(turn);

    assert_eq!(
        rewritten,
        shared(vec![
            user("rate?"),
            assistant(json!([
                text(&research::exchange_as_text("EUR to BGN", "1.95583.")),
                text(&research::exchange_as_text(
                    "BGN history",
                    "Pegged since 1999."
                )),
                text(&research::exchange_as_text("ECB note", "Unchanged.")),
                text("It's 1.95583.")
            ])),
        ])
    );
}

#[test]
fn research_as_text_leaves_turns_without_an_exchange_alone() {
    let turn = shared(vec![
        user("hi"),
        assistant(json!([thinking("short"), text("Hello.")])),
    ]);
    assert_eq!(research_as_text(turn.clone()), turn);
}

#[test]
fn cited_sources_come_from_web_search_citations_once_each() {
    let citation = |url: &str, title: &str| {
        json!({
            "type": "web_search_result_location",
            "url": url,
            "title": title,
            "encrypted_index": "opaque",
            "cited_text": "..."
        })
    };
    let turn = vec![
        user("rate?"),
        assistant(json!([
            { "type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": { "query": "EUR BGN" } },
            {
                "type": "text",
                "text": "Fixed at 1.95583.",
                "citations": [citation("https://bnb.bg/r", "BNB"), citation("https://bnb.bg/r", "BNB again")]
            },
            {
                "type": "text",
                "text": " Since 1999.",
                "citations": [citation("https://ecb.europa.eu/r", "ECB"), citation("", "empty")]
            }
        ])),
    ];

    let sources = cited_sources(&turn);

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
}
