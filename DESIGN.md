# tellm — Design

Standalone, minimal, self-hosted Telegram gateway to frontier LLMs.
Successor to the Telegram runtime of [console-chat-gpt](https://github.com/amidabuddha/console-chat-gpt),
which remains the reference implementation and the author's fallback during the port.

## Positioning

> Binary-first personal Telegram LLM gateway with first-run pairing, direct
> provider APIs, per-room model pinning, and no Docker/config ceremony.

- Usage is billed directly by your API providers. tellm never touches billing:
  it only reads the token usage each reply reports and shows what the reply
  cost (see § Usage and cost).
- **Not an agent.** No shell, no skills registry, no browser control, no MCP.
  Published builds call Telegram and model providers. A private build can
  also accept a human's explicit Council command (§ Private Council).
  Provider traffic is HTTPS by default; cleartext is limited to keyless compat
  endpoints on loopback or a per-model `allow_insecure_http = true` opt-in.
  This is deliberate.

## Architecture

```
                 ┌────────────────┐
 Telegram  <───> │ tellm (binary) │  runtime: polling loop, per-chat ordered
                 │  ├ tellm-telegram   dispatch, command router, pairing,
                 │  ├ tellm-config     first-run wizard, session state
                 │  └ tellm-core  │  unified ChatRequest/ChatResponse + Provider trait
                 └───────┬────────┘
        ┌────────────┬───┴────────┬──────────────┐
  tellm-anthropic tellm-openai tellm-compat  tellm-gemini
   Messages API   Responses API chat completions Interactions API
   Anthropic      OpenAI/xAI/Meta Ollama/DeepSeek Gemini
                                OpenRouter/...
```

**No middleware.** Each wire-format crate talks to the provider's latest
native API directly via `reqwest` + `serde`. No SDK crates, no unichat
equivalent, no router layer. Dispatch is a plain enum match in the binary.

**One crate per concern** (workspace):

| Crate | Concern |
|---|---|
| `tellm-core` | Unified types (`ChatRequest`, `ChatResponse`, `Usage`, `ThinkingLevel`, `ContentPart`), opaque-history contract, `Provider` trait |
| `tellm-telegram` | Bot API client: long polling, rich→HTML→plain delivery chain, chunking, Markdown→blocks and →HTML |
| `tellm-config` | TOML config (non-secrets), keychain/0600 secret store, explicit capability routing |
| `tellm-anthropic` | Anthropic Messages API |
| `tellm-openai` | OpenAI Responses API (OpenAI, xAI, Meta via base_url); the Sign in with ChatGPT OAuth client |
| `tellm-compat` | OpenAI chat-completions dialect (Ollama, DeepSeek, OpenRouter, any compatible) |
| `tellm-gemini` | Google Interactions API (Gemini) |
| `tellm-test-support` | Dev-only shared mock HTTP support for provider and Telegram integration tests |
| root binary | Runtime loop, command router, sessions, pairing, wizard, local Ollama lifecycle |

Inside the root binary, runtime-owned concerns are split into
`src/{runtime,model_turn,attachments,persistence,wizard,rooms,access,commands,ollama,cost,memory,summary,window,research,chatgpt,pause}.rs`.
The private `model_turn` module owns Telegram input/attachment normalization
(what a reply quotes included),
provider-neutral request construction, provider dispatch and secret lookup,
and model-response delivery. The private `attachments` module decides what a
file holds: text, read in the encoding it has, or a file passed on as it is.
`runtime` retains access checks, cancellation,
and generation-guarded commit/rollback orchestration. The private `persistence`
module owns the ordered blocking writer plus serialized room setting snapshots
and their rollback semantics. The private `ollama` module owns recognition and
lifecycle management for the narrowly supported local endpoint; `tellm-config`
deliberately keeps only nonsecret config, secret storage, and validation. The
private `cost` module turns a reply's usage into its cost line and keeps each
room's running total. The private `memory` module owns the owner's memory file
and the memory block it adds to the system prompt (see § Memory). The private
`summary` module owns the summary request and the summary block a new
conversation carries, and the private `window` module knows how much a model
takes in at once (see § Summaries). The private `research` module runs a turn
whose model delegates web search to a research model (see § Research).
The private `chatgpt` module runs the terminal side of Sign in with ChatGPT:
the browser flow, the login record and serialized token refreshes, and
hands a plan model's request its access token (see § ChatGPT sign-in). The
private `pause` module holds a message that can't be answered yet, because of
a plan usage limit (see § Usage-limit pause) or a full chat (see § Full
chats), with the messages behind it and their notices; the chat's worker runs
the pause.

## Unified parameter set

The core model is deliberately minimal — only what is common across providers:

- `model`, `system`, `history` (opaque, see below) + `input` (text / image /
  document parts for the new user turn)
- `thinking: off | low | medium | high | max`
- `web_search: bool`, `image_generation: bool`
- `research: bool`, which offers tellm's research function, and
  `research_results`, the answers to the research calls of the request
  before; a request that only answers calls has no `input` (§ Research)

Each `ChatResponse` also carries the reply's `usage`, normalized as described
in § Usage and cost, its `research_calls` (a reply with any is not finished,
and the runtime answers them and continues the turn), and an `incomplete`
flag set by the provider crate whenever the reply was cut off before
finishing. Ordinary turns still deliver partial content with a closing note;
callers that require a complete result (such as `/summary`) reject
`incomplete` responses without relying on display-text matching.

### Opaque provider state

Provider conversations carry state that must be echoed back **verbatim** on
later turns: Anthropic web-search results include `encrypted_content`
(missing or modified ⇒ 400), Anthropic thinking blocks must come back
unmodified with the `tool_use` blocks they accompany, and OpenAI Responses
reasoning/function-call
items must be replayed in stateless usage (the Python reference already does
this via `response_parser`). A fully unified history type would destroy that
state, so:

- Room history is stored as **provider-native JSON items**, opaque to the
  runtime, tagged with the wire format that produced them.
- The unified types are the construction API for new input and the
  extraction API for display — never the storage format.
- Each `ChatResponse` returns `turn_items` (the full exchange in the
  provider's own history shape); the runtime appends them verbatim.
- Requests share the stored items instead of copying them (`Arc`), and a
  provider crate writes them straight into the bytes it sends
  (`RequestBody`). An item can hold a whole file, so a running request takes
  the size of the chat once more, not once per step.
- Switching a room's wire format resets the opaque history (announced to the
  user).
- History is append-only within a conversation. Dropping its oldest turns
  would lose what they say and change the prefix every provider caches. So
  tellm offers to summarize a conversation that grows large (§ Summaries) and
  asks what to do about a message that finds it full (§ Full chats). tellm sets
  no limit of its own on a conversation's size: its model's context window and
  its provider's limits on a request do. A room holds its history in memory
  until the conversation ends.
- Verbatim replay holds only while history is append-only. When the runtime
  itself changes what precedes the kept turns (a summary that takes the place
  of the turns before them, or a `/websearch` toggle, which changes the tool
  list), it hands each kept turn back to the wire-format crate that produced
  it and sends or stores what that crate says is still replayable; a turn
  returned empty is dropped whole. The runtime still never inspects the items.
  Anthropic removes thinking blocks (see Notes); the other wire formats keep
  their turns unchanged.
- A research turn's calls and their answers are stored with the turn in the
  wire format's own shape and replayed verbatim. A request that doesn't
  offer the research function sends them through the wire-format crate,
  which rewrites them as plain text (§ Research); on Anthropic that rewrite
  also removes every thinking block, since it changes what precedes them.

Thinking-level translation (verified against live provider docs 2026-07-05;
Gemini 3.6 Flash refreshed 2026-07-26;
OpenAI availability and xAI Grok 4.5 refreshed 2026-07-10; Anthropic Claude
Opus 5 refreshed 2026-07-26; xAI and Meta top tiers and the preset models
refreshed 2026-11-16):

| Level | Anthropic Messages | OpenAI Responses | xAI Responses | Chat completions | Gemini |
|---|---|---|---|---|---|
| off | `off_effort` as `output_config.effort`, else no effort; never `thinking` | `off_effort`, else omit `reasoning` | same | `off_effort`, else omit `reasoning_effort` | `off_effort`, else omit `thinking_level` |
| low/medium/high | adaptive + `output_config.effort` | `reasoning: {effort}` | same | `reasoning_effort` | `thinking_level` |
| max | `max_effort`, else `"max"` (valid on ALL adaptive models) | `max_effort`, else `"xhigh"` | same | `max_effort`, else `"high"` ("max" not in the dialect) | `max_effort`, else `"high"` |

Validity caveats (OpenAI refreshed 2026-07-10; Anthropic refreshed
2026-07-26; xAI, Meta, and the preset models' defaults refreshed 2026-11-16):
- **"off" is configuration, like the top tier.** `/reasoning off` sends the
  model's optional `off_effort` value from `config.toml`. When that is unset
  tellm sends no reasoning setting and the provider default applies, which is
  not "no thinking": Claude Fable 5.2 defaults to `high`; gpt-6.3-astra reasons
  at its own default and lists no tier below `low`; grok-4.7 defaults to `high`;
  muse-wonder-1.0 defaults to `max`; Gemini 4 Carbon defaults to `medium`. None
  of the preset models can turn thinking off, so each preset writes its
  model's lowest tier (`minimal` for muse-wonder-1.0, checked 2026-11-17
  against dev.meta.ai; `low` for the others) and "off" is their cheapest
  setting. A model that can disable reasoning takes `off_effort = "none"`. On
  the Anthropic wire format the value is sent as `output_config.effort`
  without a `thinking` field, since effort works with or without thinking.
  User-facing text must not promise "no thinking".
- The tier above `high` differs from model to model, so it is configuration
  and not code: `/reasoning max` sends the model's optional `max_effort` value
  from `config.toml`, and the wire format's default when that is unset. The
  defaults are `"max"` for Anthropic, `"xhigh"` for Responses (accepted by
  GPT-5.2 and later, every Muse model, and every current Grok, where 4.5
  treats it as `high`; an older OpenAI model that stops at `high` needs
  `max_effort = "high"`), and `"high"` for chat completions and Gemini. Models
  that list a higher tier opt in with `max_effort = "max"`: OpenAI's GPT-5.6,
  GPT-6, GPT-6.1, GPT-6.2, and GPT-6.3 families, Meta's muse-wonder-1.0,
  muse-spark-1.3, and muse-ember-1.0, and DeepSeek over chat completions.
  No Grok model lists `max`. Gemini 4 Neon and Gemini 4 Hydrogen list `xhigh` above `high` and opt
  in with `max_effort = "xhigh"`; Gemini 4 Carbon and Argon stop at `high`
  (checked 2026-11-27 against the model pages on aistudio.google.com/docs,
  where ai.google.dev now redirects). Built-in presets write the value their
  model needs. tellm checks only
  that the value is one token; an unsupported value errors explicitly at the
  provider and the user can lower the room's level.
- Gemini thinking levels are model-dependent: gemini-4-carbon,
  gemini-4-argon, gemini-3.8-flash, and gemini-3.6-flash accept
  low/medium/high. Carbon, Argon, and 3.8 Flash reject `minimal`, so `low` is
  the lowest `off_effort` they take (checked 2026-11-16; Carbon checked
  2026-11-17 against Google's Gemini 4 Carbon developer guide).
  gemini-4-neon accepts low/medium/high/xhigh with `high` the default and
  answers `minimal` with HTTP 400, so it takes `off_effort = "low"` and
  `max_effort = "xhigh"` (checked 2026-11-27 against Google Cloud's Gemini 4
  Neon developer's guide).
- Anthropic sends the model's optional `max_output_tokens` as `max_tokens`,
  and 16000 when it is unset: thinking tokens count toward `max_tokens`, and
  4096 risked mid-thought truncation at high/max effort. The setting exists
  only for the Anthropic wire format, and validation rejects it elsewhere,
  because the other formats send no output limit. The Claude Fable 5.2 preset
  writes 64000 so that a reply at `max` effort has room to finish: Anthropic
  says to set a large `max_tokens` at `high` and above on that model and gives
  no number for it, 64k is its starting point for Claude Opus 5 at `xhigh` or
  `max` (checked 2026-11-17 against platform.claude.com, effort), and the
  model's output maximum is 128k (checked 2026-11-16).
- A larger Anthropic limit is paid for in waiting, because requests are not
  streamed and the whole reply arrives in one HTTP response. Anthropic's SDKs
  refuse a non-streamed request above 21,333 `max_tokens`, the amount they
  expect to fit in their 10-minute timeout, and its guidance is to avoid a
  large `max_tokens` without streaming. tellm keeps the no-streaming boundary
  and follows the guidance for direct integrations instead: the Anthropic
  request timeout grows with the limit at that ratio and never drops below 10
  minutes (30 minutes at 64000), and the client sets a 60-second TCP
  keep-alive so that networks which drop idle connections do not drop a long
  request (checked 2026-11-16 against platform.claude.com, thinking and API
  errors). A request that still times out is an ordinary provider error.
- **Per-model request pass-through (`[models.KEY.request]`)**: any non-plan
  model may carry an optional `[models.KEY.request]` TOML table of extra
  JSON-compatible parameters merged into every outgoing provider request
  body for that model (ordinary turns, standalone turns, `/summary`, and
  delegated `research`), without adding new fields to `ChatRequest` or
  hardcoding provider-specific knobs. Tellm-owned fields always remain typed
  on `[models.KEY]` (such as `max_output_tokens` on Anthropic, which also
  scales the non-streaming request timeout, and `thinking`/`max_effort`/
  `off_effort`, which back interactive `/reasoning`). `Config::validate()`
  rejects non-JSON TOML values (non-finite floats and TOML datetimes),
  rejects `[models.KEY.request]` on `auth = "chatgpt"` (whose plan route
  enforces its own strict schema), and rejects reserved tellm-managed keys
  per wire format:
  - Anthropic: `model`, `max_tokens`, `messages`, `system`, `tools`,
    `tool_choice`, `cache_control`, `thinking`, `stream`, plus
    `output_config.effort` (`output_config`, when present, must be a table).
  - Responses: `model`, `input`, `instructions`, `store`, `stream`,
    `background`, `previous_response_id`, `conversation`, `tools`,
    `tool_choice`, `include`, plus `reasoning.effort` (`reasoning`, when
    present, must be a table).
  - Gemini: `model`, `input`, `store`, `stream`, `background`,
    `previous_interaction_id`, `continuation_token`, `system_instruction`,
    `tools`, `response_format`, `cache_control`, plus
    `generation_config.thinking_level` (`generation_config`, when present,
    must be a table).
  - Compat: `model`, `messages`, `stream`, `stream_options`,
    `reasoning_effort`, `tools`, `tool_choice`.
  Nested JSON objects are deep-merged (`tellm_core::merge_request_fields`)
  without overwriting keys tellm sets, so a model can pass subkeys such as
  Gemini `generation_config.max_output_tokens`, OpenAI `reasoning.summary`
  or `text.verbosity`, or Anthropic `output_config.format` without
  clobbering `/reasoning`. Parameters that alter billing (such as
  `service_tier`) do not automatically adjust `[models.KEY.price]`
  estimates; invalid or unsupported provider parameters surface as ordinary
  provider API errors.
- **Capability toggles are gated at the toggle**: `/imagegen on` and
  `/websearch on` refuse in rooms whose wire format or model id can never
  honor them (image generation: Anthropic/compat/Meta/non-image Gemini models;
  web search: compat), naming the model and endpoint. Support that still varies
  per model *inside* a capable format (for example, which OpenAI models can use
  the image tool) stays a request-time error, with the error reply suggesting
  the off command. Changing a room's model (`/model KEY`, `/model pin`,
  `/model unpin`) turns off the toggles the new model can never honor, by the
  same rule, and the reply says which, so a setting chosen under the old
  model can't make every following message fail.

Notes:
- **API surface details are pinned at implementation time against live
  provider docs, with the check date recorded in a source comment** — never
  from anyone's cached knowledge. Current pins (checked
  2026-07-04): Anthropic web search is `web_search_20260318` with
  `allowed_callers: ["direct"]` — from `_20260209` onward the default routes
  search through server-side code execution (dynamic filtering), which tellm
  doesn't want for plain chat.
- Anthropic `budget_tokens` is **dead** on current models (400) — never send it.
- Anthropic requests send `anthropic-version: 2026-10-21`, the latest API
  version, and the key as `Authorization: Bearer`, which the API accepts
  like `x-api-key` and the SDKs send from that version on (checked
  2026-12-12 against platform.claude.com, versioning and the 2026-10-21
  migration guide). The version rejects `temperature`, `top_p` and `top_k`,
  a `document` block directly in an assistant message, and a user text
  block with `citations`. tellm sends none of these: documents and plain
  text come only from the user's own message, and citations only sit on the
  assistant's text, which is replayed as the assistant's.
- Anthropic prompt caching (checked 2026-12-12 against platform.claude.com,
  prompt caching): a breakpoint caches the prompt up to itself only, so a
  marker on the system block alone left every turn re-billing the whole
  history at the full input rate. Each request now sends three
  `{type: ephemeral}` markers (5-minute TTL): on the system block, which
  keeps tools and system cached when the history changes; the top-level
  `cache_control` (automatic caching), which lands on the last cacheable
  block and moves forward as the conversation grows; and the last block of
  the last user message before the final one, where the previous request's
  automatic breakpoint wrote its entry. The third is there because a hit is
  looked for at most 20 positions back from a breakpoint, and a reply with
  many search and citation blocks can push the new breakpoint past the last
  write. Markers change no content; they exist only in the request body,
  never in stored turns. Keep the system prompt byte-stable (no timestamps —
  see the silent-invalidator list in Anthropic's caching docs).
- A one-off request, one whose input no later request normally sends again
  (`ChatRequest::one_off`: a message-mode turn, a shared group's standalone
  turn, a research brief), skips the cache write for that input when it
  offers no tools. Message mode keeps the latest exchange so that `/mode
  chat` can continue from it; the first chat-mode request after a switch
  then sends that exchange again without a cache hit, a rare cost that a
  write on every message-mode turn would not repay. Writes occur only at a
  breakpoint and cost 1.25 times the input rate, so on Anthropic it sends no
  top-level `cache_control`; the system block's marker still caches tools
  and system (checked 2026-12-18 against platform.claude.com, prompt
  caching). On Gemini it sends `cache_control: {mode: "off"}`, which stops
  that request's writes and keeps cache reads, since Gemini 4 writes cost
  1.25 times the input rate from 2027-01-12 (checked 2026-12-18 against
  aistudio.google.com, caching and the v1 Interactions API reference). The
  flag follows the room's mode, not an empty history: a chat's first turn is
  read back by its second. A request with tools keeps writing, since a
  research continuation reads its input back and Anthropic caches server
  tool results on its own. Other wire formats ignore the flag.
- Handle Anthropic `stop_reason: refusal` before reading content.
- Handle Anthropic `stop_reason: pause_turn` inside the provider crate by
  continuing the request with the paused assistant message appended; return all
  assistant messages from the loop in `turn_items` so opaque history remains
  replayable. A request with a `max_requests` stops there with an error; a
  summary sets it (§ Summaries). The runtime subscribes to terminal resets
  before checking the turn's generation. The client checks that subscription
  before each HTTP send, including continuations on the research model.
  Cancellation preserves the usage already returned to the client and
  never charges the reset conversation.
- Handle Anthropic `stop_reason: max_tokens` (checked 2026-11-16 against
  platform.claude.com, stop reasons and the Claude Fable 5.2 migration
  guide): thinking counts toward the limit, so a reply can stop mid-answer or
  before any text. A cut-off answer is delivered with a closing note that says
  so, while the stored turn keeps the model's own content. A reply cut off
  before any text is a provider error, and the error reply suggests
  `/reasoning low` or a higher `max_output_tokens`.
- The same rule holds on the other wire formats (checked 2026-11-27
  against developers.openai.com, reasoning guide and API reference). A
  Responses reply with `status: incomplete` and `incomplete_details.reason:
  max_output_tokens` (which also covers a full context window) gets the
  cut-off note, another reason gets a general one, and `content_filter` is
  a refusal. A chat-completions reply with `finish_reason: length` gets the
  cut-off note. Either one without text is a provider error whose reply
  suggests `/reasoning low` or `/summary`; `max_output_tokens` is named
  only for Anthropic, the one wire format that takes it.
- Handle Anthropic `stop_reason: model_context_window_exceeded` (checked
  2026-11-27 against platform.claude.com, handling stop reasons): the reply
  stopped because the chat filled the context window. A cut-off answer gets
  a closing note pointing at `/summary`; one without text is the same
  context-window error as an oversized prompt, so the chat asks what to do
  (§ Full chats).
- A chat-completions 200 is not always an answer (checked 2026-11-27
  against openrouter.ai, API errors): a body with an `error` object and no
  `choices`, or with an `error` on `choices[0]` and `finish_reason: error`,
  is a provider error carrying that message, and a body with no choice at
  all is an error too, never an empty turn.
- Every client looks at the HTTP status before it parses the body. A
  success must be JSON; an error body that is not JSON (an HTML or
  plain-text page from a proxy or gateway in front of the API) becomes an
  API error with that status and a one-line excerpt, the page title for
  HTML, instead of a JSON decoding error that hides the status.
- A request that is too large for the model is told apart from other API
  errors only where the provider documents an error for it. Over the context
  window: Anthropic's HTTP 400 `invalid_request_error` "prompt is too long"
  (platform.claude.com, context windows); OpenAI's `error.code`
  `context_length_exceeded` (developers.openai.com: the Responses reference
  says only that such a request fails with a 400, and OpenAI's Agents API
  error table defines this code as "Input exceeds the model's context
  window"); OpenRouter's `error.metadata.error_type` `context_length_exceeded`
  on chat completions (openrouter.ai, errors), all checked 2026-11-19; and
  Meta's HTTP 400 "the model's context length is only …", matched without
  regard to capitalization because there is no code for it
  (dev.meta.ai, error handling, checked 2026-12-26). Over the bytes one
  request may have (checked 2026-12-22): Anthropic's HTTP 413
  `request_too_large` and OpenRouter's `payload_too_large`. No other 413 is
  read this way: it could come from a proxy, and Meta documents one for a
  stored reply (`store: true`, which tellm never sends) that comes after the
  model has run. xAI, Gemini, DeepSeek and the rest of the chat-completions
  dialect document none, so theirs stay ordinary API errors. So does an error
  with one of these codes under another HTTP status: a server error may come
  after the model has run. A recognized one becomes
  `ProviderError::ContextWindowExceeded`: the chat asks what to do (§ Full
  chats), and a summary request goes out again with the older half of its
  turns (§ Summaries).
- An error is told apart by whether the model had run. A request turned down
  by an HTTP 4xx status cost nothing. A reply that arrived but is no use (a
  refusal, one cut off before any text, one that broke off), or a later
  request of the same reply that failed, was probably billed: it becomes
  `ProviderError::AfterAnswers`, which holds the error and what each answered
  request reported. tellm never sends such a request again on its own, not
  even a smaller one.
- A reply with neither text nor an image is a failed turn in every wire
  format: nothing is stored and the chat gets an error. Stored, it would be
  replayed as a question without a visible answer, and a reasoning-only turn
  can break the room, because Meta answers a reasoning item that sits directly
  before a user message with HTTP 400 (checked 2026-11-16 against
  dev.meta.ai).
- Anthropic thinking blocks are bound to everything sent before them:
  `system`, `tools`, and every earlier message (checked 2026-11-16 against
  platform.claude.com, preserved thinking / prefix checks). Replaying one
  after any of that changed is a 400 on Claude Fable 5.2 and can be one on the
  other models with preserved thinking. `/role` resets the history, so the
  edits tellm makes under a kept one are a summary in place of its older turns
  and the web-search tool toggle. After either, `tellm-anthropic` removes
  every `thinking` and `redacted_thinking` block from the kept turns — all of
  them, because a block may not be left out from between two that stay — and
  the model continues without that earlier reasoning. An assistant message
  that held only thinking is removed, and a turn left with no assistant
  message is dropped whole.
- OpenAI/Meta/xAI Responses are used statelessly (`store: false`): prior
  provider-native input/output items are replayed in `input`, and every
  response `output` item is returned in `turn_items` verbatim, so encrypted
  reasoning can be replayed on later stateless turns. OpenAI returns
  `encrypted_content` on reasoning items by default under `store: false` and
  calls `include: ["reasoning.encrypted_content"]` a legacy value it accepts
  but doesn't require, so OpenAI requests omit it (checked 2026-12-12
  against developers.openai.com, reasoning and conversation-state guides).
  xAI and Meta get the flag at every level, `off` included: their models
  reason anyway, both return encrypted reasoning only on request (grok-4.7
  always does), and Meta answers a replayed reasoning item without it with
  HTTP 400 (checked 2026-11-16 against docs.x.ai and dev.meta.ai).
- Every Responses provider gets the system prompt as the first item of
  `input`, never as top-level `instructions` (checked 2026-11-19). Models
  starting with GPT-6.2 append `instructions` after `input` and bill them at
  the uncached rate, and OpenAI says to put reusable instructions in a
  `developer` message as the first input item (developers.openai.com, latest
  model and keep the prefix unchanged). The role is `developer` for OpenAI
  and Meta, whose Responses docs accept it and recommend it for behavior
  instructions (dev.meta.ai), and `system` for xAI, whose docs put the
  system prompt first with that role and never mention `developer`
  (docs.x.ai). The role follows the provider detection in the next note,
  not a per-model list.
- Responses selects xAI or Meta by the hostname in the base URL. The xAI
  hosts are `api.x.ai`, `api.grok.com` and their `mtls.` variants. Meta uses
  `api.meta.ai` (checked 2026-12-26 against docs.grok.com and dev.meta.ai).
  These hosts take precedence over model aliases. For other hosts, including
  proxies, a model id starting with `grok-` or `muse-` selects xAI or Meta.
- OpenAI Responses web search uses the `web_search` tool. xAI Responses uses
  `web_search` plus `x_search` for tellm's search toggle (checked
  2026-07-09 against docs.x.ai for Grok 4.5). Meta Model API Responses uses
  the same `web_search` tool,
  supports image understanding through `input_image` and `input_file`, and
  does not support the `image_generation` tool on its reasoning models
  (checked 2026-12-26 against dev.meta.ai). OpenAI and xAI image generation
  use `image_generation` (checked 2026-12-26 against developers.openai.com and
  docs.grok.com), and `image_generation_call.result` base64 payloads become
  `GeneratedImage` with their PNG/JPEG/WebP media type preserved from
  `output_format` or the decoded signature; Meta image generation remains
  unsupported in the Responses crate.
- The Responses research function (checked 2026-12-12 against
  developers.openai.com, function calling, reasoning and prompt caching;
  dev.meta.ai, tool calling; docs.grok.com, function calling) is a flat
  `{"type": "function", "name", "description", "parameters", "strict":
  true}` tool, where strict mode needs every property required and
  `additionalProperties: false`; xAI documents no `strict`, so its copy has
  none. A call is a `function_call` output item with `call_id`, `name` and
  `arguments` as a JSON string, and parallel calls are on by default. The
  answer is a `function_call_output` input item with the same `call_id`.
  Under `store: false` the reasoning items that came with the calls are
  replayed with them in order, which verbatim `turn_items` already do. A
  `function_call` without a `call_id` is a provider error, and so is a reply
  with `status: incomplete` that holds a call. No `tool_choice` is sent:
  the model decides, and Meta accepts only `auto`. Gemini and
  chat-completions report the function as unsupported before any provider
  call.
- The Anthropic research function (checked 2026-12-12 against
  platform.claude.com: define tools, handle tool calls, thinking with tool
  use, handling stop reasons, prompt caching) is a client tool `{"name",
  "description", "input_schema"}`. A reply that calls it stops with
  `stop_reason: "tool_use"` and holds one `tool_use` block (`id`, `name`,
  `input`) per call, and each gets its own `tool_result`. The next
  request appends that reply unchanged as an assistant message and follows
  it with a user message whose `tool_result` blocks (`tool_use_id`,
  `content`) come first, with the same `tools`. The reply's thinking blocks
  must come back complete and unmodified, which verbatim `turn_items` do. A
  reply that stops at `max_tokens` or the context window while holding a
  `tool_use` block has an incomplete call and fails with the same tips as a
  reply cut off before any text; a `tool_use` without an `id` is an error.
  No `tool_choice` is sent: Claude Fable 5.2 and the other models with
  preserved thinking reject forced tool use with a 400, and a change would
  invalidate the cached messages. No `strict` either: tellm checks the brief
  itself. Each follow-up request reads the history from the cache like any
  other request (prompt caching above).
- Chat-completions compat uses the broad OpenAI/Ollama dialect: `messages`,
  `stream: false`, `reasoning_effort`, and image input via `image_url` data
  URLs, while leaving output length to the endpoint's default rather than
  sending `max_tokens` (checked 2026-07-04). A user turn of text parts only
  goes as one string, its parts separated by a blank line, so a quoted
  message, a text file and the question about them don't run together. Web search, image generation, and
  documents are reported as unsupported before any provider call.
- Gemini Interactions uses `POST /v1/interactions`, `x-goog-api-key`,
  `store:false`, `stream:false`, `system_instruction`, and stateless `input`
  as an array of Interactions `Step` objects (checked 2026-07-26 against
  ai.google.dev for Gemini 3.6 Flash; rechecked 2026-11-16 for Gemini 4
  Argon). The path is the stable `v1` version: the Interactions API is
  generally available, `v1` takes the same request fields and returns the
  same steps and usage as `v1beta`, and Google supports a stable version
  for its major version's lifetime, while `v1beta` may change (checked
  2026-12-12 against aistudio.google.com, Interactions API reference and
  API versions). Gemini 4 Argon is deprecated: from 2026-12-15 Google
  sends its requests to Gemini 4 Carbon at Carbon's rates (checked
  2026-12-12 against aistudio.google.com, models and changelog). Gemini 4
  Carbon is a drop-in model id on the same API (checked
  2026-11-17 against Google's Gemini 4 Carbon developer guide), and so is
  Gemini 4 Neon, whose Interactions thinking levels are lowercase (checked
  2026-11-27 against Google Cloud's Gemini 4 Neon developer's guide).
  Requests omit deprecated sampling parameters and end in a `user_input`
  step, never a prefilled model turn. Interaction statuses and safety blocks
  are handled by state (checked 2026-12-21 against aistudio.google.com,
  Interactions API reference, API errors, and safety settings): `completed`
  returns the reply as usual; `incomplete` preserves safe partial text or
  images and `usage` with a closing cutoff note on the user-facing text only
  (kept out of opaque `turn_items`), fails without storing anything when
  empty, and refuses when a safety error is reported; `failed` becomes a
  refusal on documented safety block codes and an API error otherwise;
  `cancelled` becomes an API error; follow-up states that need polling,
  tool actions, or a continuation token (`in_progress`, `requires_action`,
  `requires_continuation`, `queued`, or unknown, including long decode past
  64K output tokens on Gemini 4 Carbon, Neon, and Argon) are reported as
  unsupported follow-up handling. On the HTTP 400 error path, documented
  safety blocks (`safety`, `jailbreak`, `prohibited_content`, `blocklist`,
  `recitation`, `spii`, `image_safety`, `image_prohibited_content`,
  `image_recitation`, or the documented `Input blocked:` prefix without a
  non-safety string error code) become `ProviderError::Refusal`; arbitrary
  HTTP 400 errors stay ordinary API errors.
  Raw response `steps` are replayed through `turn_items`
  verbatim, including `thought` and Google Search call/result signatures.
  Web search is `tools: [{type:"google_search",
  search_types:["web_search"]}]`; image generation is allowed only for Gemini
  image model ids and sends `response_format: {"type":"image"}`;
  generated image content becomes `GeneratedImage`. The image-model gate is a
  fail-closed naming heuristic, not a capability-discovery API: an id counts
  when it contains `-image` (gemini-3.1-flash-image, gemini-3-pro-image) or
  `nano-banana` (gemini-nano-banana-3 and earlier gemini-nano-banana-2.1;
  checked 2026-12-26). Update it when Google's public image model ids change
  shape again.
- **File upload requires no extraction.** Files and images pass through
  natively, each only to a provider that documents its type (checked
  2026-12-22: platform.claude.com Files API; developers.openai.com file
  inputs, audio understanding, and Sign in with ChatGPT limitations;
  docs.grok.com files; dev.meta.ai file handling; ai.google.dev Interactions
  API reference):

  | File | Anthropic | OpenAI API | ChatGPT plan | xAI | Meta | Gemini | Chat completions |
  |---|---|---|---|---|---|---|---|
  | PDF | yes | yes | yes | yes | yes | yes | no |
  | Word, Excel, PowerPoint | no | yes | yes | no | no | yes | no |
  | OpenDocument | no | only `.odt` | only `.odt` | no | no | yes | no |
  | RTF, Pages, Keynote | no | yes | yes | no | no | no | no |
  | Voice note (OGG) | no | GPT-6.3 Astra | no | no | no | yes | no |
  | Audio file | no | GPT-6.3 Astra | no | no | MP3, WAV | yes | no |
  | Video | no | no | no | no | MP4 | yes | no |

  Documents go as Anthropic and Gemini `document` blocks and as Responses
  `input_file` items, recordings as Gemini `audio` and `video` blocks and as
  Responses `input_audio` and `input_video` items. OpenAI and Meta take the
  bytes as a data URL, xAI as plain base64 with the type in `mime_type`
  (docs.x.ai/openapi.json). Any other file is refused by its provider crate
  before the request is sent (`unsupported_file` in the core), since a
  provider that ignored the file would bill an answer to the words around it
  alone. The reply names the file and a way around it: a PDF or text, a
  screenshot for a chat-completions model, or `/model`.
  - The core has no variant per kind: a `Document` is any file, told apart by
    its media type.
  - Which OpenAI models take audio is left to OpenAI, which refuses it for the
    others, so a new model needs no change here. OpenAI reads video only
    through a tool of its own (`video_read`) that works on uploaded files,
    which tellm doesn't offer (no agent tooling).
  - Telegram's own kinds (voice note, audio, video, round video message, and a
    GIF, which arrives as a document) stand in for a missing type or name.
- **A text file goes to every model as text**, under a heading with its name
  (`File notes.md:`): plain text, Markdown, CSV, code, subtitles, SVG and any
  other file that holds valid UTF-8, or UTF-16 with a byte order mark, and no
  control character that text never has. CSV goes as text too, not as a
  native file: OpenAI reads only the first 1,000 rows of a native one (checked
  2026-12-22, developers.openai.com file inputs). A file's extension counts
  before the type the sender's app declared.
  - An older encoding is a guess, so tellm makes it only for a file whose name
    or type says it is text and that holds no such control character; any
    other file is never read that way. `chardetng`, the detector Firefox uses,
    names the encoding (Windows-1251 and the other web encodings) and
    `encoding_rs` decodes it. The heading then tells the model
    (`File list.txt, read as windows-1251:`), since a file of a word or two
    can be misread.
  - A file that says it is text keeps its text around a few damaged bytes or
    control characters, such as the end of a cut-off log or the zeros a crash
    leaves in one. They show as `�`, which the heading says too.
  - A file that says it is text but can't be read fails the turn before any
    request, naming the file.
  - RTF stays a file even under a Word document name, since sending it
    as text would bill its markup and embedded pictures. An explicit
    text or source file keeps its literal RTF markup as text.
- **Images.** Telegram photos always arrive as JPEG. An image sent as a file
  gets its type from its first bytes, since the sender's client may name
  another one or none; the type it names counts only for a kind tellm doesn't
  know. JPEG and PNG signatures suffice on their own. Signatures that
  could be plain text also need a zero byte within the first 32 bytes.
  Anthropic and OpenAI take JPEG, PNG, GIF and WebP (checked 2026-11-27,
  platform.claude.com vision and developers.openai.com images and vision);
  Gemini also takes HEIC, HEIF, BMP and TIFF; xAI and Meta check their own. An
  image of another type is refused before the request is sent, and the reply
  suggests sending it as a photo.
- **No streaming, with one exception.** Telegram delivers complete
  messages; providers are called non-streaming. This deletes the largest
  complexity class of the parent app. The exception is a model on a ChatGPT
  plan, whose route accepts only streamed requests: its client reads the
  stream to the end and hands back one finished reply (§ ChatGPT sign-in),
  so nothing past the client sees a stream.
- HTTP clients use explicit timeouts. Provider calls have a 10s connect timeout
  and long total timeout for multi-minute turns; production instances of each
  wire-format client share a process-wide `reqwest` connection pool. Telegram
  calls use bounded request/upload/download timeouts and long-poll timeout plus
  a grace window.
- A transport error is reported with its cause from the error's source
  chain, as in "error sending request for url (…): operation timed out", in
  the log and in the chat's error reply. reqwest's own message reads the same
  for a timeout and for a connection the other end closed. A timeout's reply
  suggests a lower `/reasoning` level.

## Usage and cost

The reply footer shows the turn's cost or, on a ChatGPT plan, its usage
and an optional comparison at API rates.
tellm reads only what the provider already returns with the reply; it never
calls a billing API and never fetches prices.

- `ChatResponse.usage` is a provider-neutral `Usage` with disjoint buckets:
  ordinary input (neither read from nor written to a cache), cache reads,
  cache writes, output (reasoning included, since every provider bills
  reasoning as output), the reasoning part of that output for display,
  provider-native searches to price, other web actions, and the cost the
  provider reports, if any.
  Disjoint buckets matter because the shapes differ: OpenAI-style APIs count
  cache reads and writes inside their input total, while Anthropic reports
  them beside it. Each wire-format crate converts its own shape; a reply made
  of several requests (Anthropic `pause_turn`, a research turn) sums them for cost, and
  records the last request's input plus output as the conversation's size,
  since each request resent everything before it. `usage` is `None`
  when the provider sent no usage block, and missing fields count as zero.
- Field mappings (checked 2026-11-18):
  - Anthropic Messages: `input_tokens` is input outside the cache;
    `cache_read_input_tokens` and `cache_creation_input_tokens` are reported
    beside it; `server_tool_use.web_search_requests` counts billed searches
    (platform.claude.com, prompt caching and pricing).
  - OpenAI Responses: `input_tokens` includes
    `input_tokens_details.cached_tokens` and
    `input_tokens_details.cache_write_tokens`, so ordinary input is the
    remainder; `output_tokens` includes `output_tokens_details.reasoning_tokens`
    (developers.openai.com, prompt caching). A null usage block gives no
    usage. OpenAI's `tool_usage.web_search.num_requests` gives the billable
    search count when present, including zero. Otherwise tellm estimates
    it from `web_search_call` output items, excluding `open_page` and
    `find_in_page` actions. All web actions still count as web use for
    research and context measurement (developers.openai.com, Responses
    reference and web search). Meta and xAI keep the per-item count.
    Meta Model API reports the same OpenAI-shaped fields and no cost.
  - xAI Responses adds `usage.cost_in_usd_ticks`, the billed amount after
    caching discounts and including server-side tool fees, at 10^10 ticks per
    US dollar (docs.x.ai, cost tracking).
  - Chat completions: `prompt_tokens` includes
    `prompt_tokens_details.cached_tokens` and, where the endpoint bills
    writes, `prompt_tokens_details.cache_write_tokens`; `completion_tokens`
    includes `completion_tokens_details.reasoning_tokens` (openrouter.ai usage
    accounting). DeepSeek reports cache reads as `prompt_cache_hit_tokens`
    (api-docs.deepseek.com, context caching). OpenRouter's `usage.cost` is
    the amount charged in credits, which are US dollars; it is read only from
    an openrouter.ai URL, because the field has no shared meaning in the
    dialect.
  - Gemini Interactions: `total_input_tokens` is the prompt and
    `total_cached_tokens` the cached part of it; `total_thought_tokens` is
    added to `total_output_tokens`, since output is billed including thinking;
    `grounding_tool_count[].count` becomes web searches, which Google bills
    per query (Google's Interactions API reference and the js-genai
    Interactions `Usage` type; ai.google.dev pricing).
    `total_tool_use_tokens` is not priced: Google Search, the only Gemini
    tool tellm sends, reports none there. Its retrieved results appear in
    no token field, and the search tool's own instructions, which Google
    bills for Gemini 4 Neon along with every other token the model
    processes, are part of `total_input_tokens` (aistudio.google.com
    pricing and the usage of a grounded request, checked 2026-11-29).
    From 2027-01-12 Google bills cache writes on Gemini 4 models at 1.25
    times the input rate, but the usage reports reads alone
    (`total_cached_tokens`) and no write count, so the cost line cannot
    price them (checked 2026-12-12 against aistudio.google.com pricing,
    changelog and the Interactions API reference).
- Cost of one reply: a cost the provider reports wins, because it is what was
  billed. Otherwise the model's optional `price` table in `config.toml` gives
  an estimate: each bucket times its per-million-token price, plus searches
  times the per-1,000 search price. Only `input` and `output` are required; a
  missing cache price falls back to `input`. A missing search price counts
  searches as free. Prices are the user's to keep current. Without a reported cost or a
  price, the reply shows its token counts instead.
- A price table can include `[models.KEY.price.long_context]`. When a
  single provider request's total input exceeds `above_input_tokens`,
  `input_multiplier` scales that request's input charges including cache
  reads and writes, and `output_multiplier` scales its output charge; the
  search fee stays flat (checked 2026-12-21 against
  developers.openai.com/api/docs/models/gpt-6.3-astra). Multi-request
  replies — a research turn's main-model requests, multiple successful
  research calls, and Anthropic `pause_turn` continuations — price each
  provider request under its own tier and sum the resulting costs before
  display rounding, while keeping summed token totals and the last
  request's context size. The running chat total never selects a tier.
- A ChatGPT plan reply uses its optional model price only for an
  illustrative API equivalent. The room records this separately from
  spending, adding each reply's estimate before display rounding. The
  footer shows this reply's input, cache reads, output, searches and
  other web actions, running input and output, and, when priced, the
  reply and chat API equivalents. Missing usage leaves the totals
  explicitly partial. A plan model used as a researcher contributes no
  API charge to the room model's bill.
- Delivery: the cost line follows the reply text after a blank line, or comes
  as its own message after an image-only reply. Only the delivered copy
  carries it; the stored turn keeps the model's own content, so the model
  never sees its bill. An estimate is marked `≈`; a chat total that includes
  replies with no known cost is marked `≥`.
- Outside the ChatGPT plan, the line ends with the conversation's size
  against the model's token budget (`summary_tokens`, defaulting to 150k;
  § Summaries), for example `· 48k of 150k tokens`.
  It is left out when the size is unknown: the provider reported no usage,
  or the room is in message mode. After a reply that couldn't measure it
  (a native web search on Responses or Anthropic, § Summaries) it reads
  `· ≥ 6k of 150k tokens` (using that same model threshold): the last
  measured size. `/cost` shows the size and threshold too.
- `/cost` also shows the conversation's cache hit rate: cache reads as a
  share of all input tokens (ordinary, cache reads and cache writes), summed
  over its replies. It appears once a reply has reported nonzero input.
  On the plan, `/cost` also counts replies with a reported cache read,
  links to ChatGPT usage settings, and shows the latest available context
  estimate, marking a measurement taken before web use.
- Each room keeps the running total of its current conversation in memory,
  like the conversation itself. A reply's cost joins the total only when its
  turn is committed, so a reply dropped by a reset never counts toward the
  new chat. A summary reply (§ Summaries) counts toward the conversation it
  summarizes, and the conversation that carries it starts at zero. The total starts over with the conversation: `/new`, `/model`,
  `/role`, `/mode message`, and the terminal `reset`. A failed reply is not
  counted even though the provider may have billed it, so the provider's own
  billing stays the source of truth. A summary is counted in full, since it can
  take more than one request: every request its model answered, also when the
  reply was no use. One that reported no usage makes the line a lower bound
  (`≥`).
- A research turn (§ Research) adds the research model's share: its usage
  priced with its own `price` table, shown beside the amount, for example
  `Cost ≈ $0.062 (2 searches, research ≈ $0.033)`. The searches count both
  models' searches. The room model's tokens alone make the conversation's
  size and its cache hit rate, since the research model's requests are not
  part of the conversation. A research share with no known cost makes the
  line `Cost ≥` the known part and says `research cost unknown`; research
  calls that all failed say `research failed`. `/cost` adds a line with the
  research model's calls, failures, searches, tokens and cost, and when a
  cost is unknown it names the first of the two models without a price.

## Memory

- A short list of facts the owner curates (age, family, where they live,
  standing preferences) that tellm adds to the system prompt, so they don't
  have to be repeated in every new conversation. It holds facts, not
  conversations; conversations still don't persist.
- File: `config_dir()/memory.md`, next to `config.toml`. One fact per line,
  with an optional `- ` or `* ` bullet; lines starting with `#` are comments.
  tellm edits it line by line, so the owner's comments and layout survive.
  It is written atomically with mode `0600` and tightened to `0600` whenever
  it is read, since an editor can save it as `0644`; a file that can't be made
  private is not used. A missing file is an empty memory. Edits from
  different chats are serialized.
- Only the owner writes it, with `/remember` and `/forget` or by hand. Models
  get no tool to write it (see Non-goals), so it never collects a model's
  guesses.
- Size limit: 4,096 characters of facts (bullets and comments don't count),
  counted as Telegram counts text (UTF-16 code units), so the facts fit one
  Telegram message (checked 2026-11-28 against
  core.telegram.org/bots/api#sendmessage): about 1,000 tokens per request.
  `/remember` refuses to go over it. A
  hand-edited file over the limit, or one that can't be read, is not used: the
  conversation starts without memory and the chat gets a notice saying why.
- Where it applies: the room setting `memory` in `rooms.toml`. Unset, it is on
  only in an owner's direct chat with the bot, recognized by its chat id being
  an owner's user id (Bot API user dialog ids equal user ids; checked
  2026-11-18 against core.telegram.org/api/bots/ids). A shared group never
  uses it, whatever its setting (§ Shared groups). It is off in groups and
  in other people's chats unless the owner runs `/memory on` there, so the
  owner's facts reach no one else by default.
- System prompt: the room's role, a blank line, then a header line and the
  facts as a bullet list. A carried summary follows the memory block
  (§ Summaries).
- A conversation keeps the memory it started with. The runtime reads the file
  whenever it builds a request in a room with memory on, but uses it only for
  a request that sends no history: the first turn of a conversation and every
  message-mode request. Later turns reuse the block the room stored when an
  earlier turn committed. The system prompt therefore stays byte-stable for
  prompt caching, provider state is never replayed under a changed system
  prompt, and editing memory never resets a conversation the way `/role`
  does. Changes take effect in the next conversation. The stored block is
  cleared with the conversation (`/new`, `/model`, `/role`, `/mode message`,
  terminal `reset`).
- Privacy: in a room with memory on, every request carries the facts to that
  room's provider. tellm does not log them. A research model never gets them
  (§ Research).

## Summaries

- `/summary` (also typed as `/new summary`) asks the room's current model for
  notes on the older part of the conversation, sends them to the chat, and
  starts a new conversation that carries them and the newest turns, word for
  word. tellm never summarizes on its own: a summary sends the older part of
  the conversation once more, so it runs only when asked. Like `/new`,
  `/summary` is not owner-gated. It is its own command so the command menu
  reaches it, and so a tip that names it links to it: Telegram links only the
  command name, and in "/new summary" the link would start a fresh chat.
- The newest whole turns stay as they are, up to a quarter of the
  conversation's size. A turn's size is what the conversation grew by, as its
  replies measured it (see Budget below). A turn whose reply couldn't measure
  it gets its share of the next measurement by its bytes, and bytes decide
  alone when a server reports no usage. When the newest turn is over a quarter,
  the notes cover everything. A summary that stopped early keeps its choice
  until the conversation goes on, so running it again leaves the same turns.
- The summary request is an ordinary turn of the conversation: the same model,
  system prompt, tools, web-search and image settings, and effort as any turn
  in the room, built by the same request path, with the history from its start
  up to the turns that stay. Only the user message differs: a fixed
  instruction in `summary.rs` asking for compact notes (facts, decisions and
  why, open questions, next steps) in the conversation's language, without web
  search. The request prefix is therefore the one the provider has cached.
- The summary leaves out what the new conversation gets on its own: the
  instruction says the role and the saved memory facts come again, so the
  notes skip what they already say unless the conversation changed it. A
  carried summary is replaced, so the instruction asks to keep what still
  matters from it. The role and memory stay in the summary request itself:
  without them its system prompt would differ, and the provider could not
  serve the history from its cache.
- One request is enough unless the conversation is near the model's limit and
  its newest turn is over a quarter of it. The notes, and any thinking before
  them, share the context window with the input, so each request leaves a
  sixteenth of the window free, or 4,000 tokens (a quarter of a small one) if
  that is more. A second request then goes on where the first one stopped,
  with the first notes in its system prompt; a turn too large for that room
  goes alone. No turn is sent in both.
- `window.rs` lists the windows that providers document for their models, and
  Ollama says which window it loaded a local model with (§ Configuration). A
  model's optional positive `context_window` setting in `config.toml` overrides
  the built-in table (so future or custom models work without a code update),
  while local Ollama's live `/api/ps` measurement still takes precedence when
  available. For models without a known or configured window, and on the
  ChatGPT plan unless `context_window` is set, a request leaves nothing free
  until the provider has refused a message as over the window (§ Unified
  parameter set). From then on the conversation's last size stands in for the
  window, since the provider took that much.
- One turn can be too large for any summary: its measured size leaves less
  than 16,000 tokens (a 32nd of a window under 512,000, but at least 4,000, or
  a quarter of a small one) for the notes, or the provider turns it down on
  its own. Only that turn is left out. It has to be more than half of the
  conversation, since the model took in all of it together. It goes at the
  moment the notes on the turns around it are stored, or when nothing else was
  to be summarized, so a request that fails loses nothing. tellm says so in a
  reply to the user's message, and a reply to that message sends it to the
  model again. A turn that is all there is stays, and so does everything when
  another turn has no room either, which happens when Ollama loads the model
  with a smaller window than before. The chat then says why it can't be
  summarized.
- A summary takes at most two requests that the model answers, all told: the
  answer after a refused research call and the rest of a paused reply
  (`pause_turn`) count too. If the provider turns an input down as over the
  window, which costs nothing and doesn't count, the older half of its turns
  goes next. After any other failure, a reply that filled the window included,
  only the user sends the summary again.
- The notes of each request replace the turns they cover at once. When the
  second one fails, or both are used and some of the older part is left, the
  chat goes on with the notes so far and everything after them, says so, and
  `/summary` goes on from there.
- The summary is the old conversation's last reply: what its requests cost,
  failed ones included, joins that conversation's total and gets the usual
  cost line, without a chat size, but it is not stored as a turn. The room
  keeps the notes in memory only, like the conversation. The kept turns now
  follow a different history, so they go through their wire-format crate (§
  Opaque provider state).
- The new conversation's system prompt is the role, the memory block as of its
  first message, and then "Summary of the earlier part of this conversation:"
  with the summary, each separated by a blank line. The summary is fixed from
  the reset until the conversation ends, so the system prompt stays
  byte-stable like the memory block. `/new`, `/model`, `/role`, `/mode
  message` and the terminal `reset` clear it with the conversation.
- A summary never researches. In a room whose model has a research model, the
  summary request offers the research function like every turn, so its tool
  list and cached prefix stay the conversation's, but a call gets a fixed
  answer that research is not available while summarizing. That answer takes
  one of the summary's two requests.
- A chat without history, or in message mode, has nothing to summarize and
  is told so. A failed summary request, or a reply without text, leaves the
  conversation unchanged, and the chat says so, with what it cost.
- Budget: after each committed chat-mode reply the room records the
  conversation's size, that reply's input tokens in every bucket (ordinary,
  cache reads, cache writes) plus its output tokens, as the provider
  reported them; for a reply that took several requests, the last one's. A
  local Ollama reply counts without its thinking, which most of Ollama's
  templates leave out of the next prompt.
  Unknown usage records no size. Message mode has no running budget, but
  keeps the latest exchange's measured size for the window check if the
  user switches to chat mode. A reply
  whose provider ran its own web search inside the request on the Responses
  or Anthropic wire format measures nothing: after each search the model
  reads the conversation again, and the usage bills every pass, so its input
  counts the conversation several times over. A live run on 2026-12-12
  showed it: GPT-6.3 Astra reported 54.1k after a reply with six searches
  and 8.8k for the next one without, and Claude Fable 5.2 115.4k then 77.8k;
  neither provider documents how such a reply's input is counted (checked
  2026-12-12). Such a reply keeps the last measured size as a lower bound,
  shown as `≥`, until a later reply measures it again; a lower bound at the
  budget still brings the offer. Gemini's grounding bills none of the
  retrieved results, so its replies measure as usual, and a research turn's
  model never searches itself. When the size reaches the model's
  `summary_tokens` threshold (defaulting to `CONTEXT_SUMMARY_TOKENS`,
  150,000, when unset), tellm offers a summary right after delivering that
  reply, once per conversation: a message that says what size the chat reached
  and what each choice does and costs, with three buttons. Where no token
  count tells the size — on the ChatGPT plan, from a server that reports none
  or zeros, or with only a lower bound below the threshold — 4 MiB of history
  brings the offer, which in practice takes files. For the summary it names
  how many of the latest exchanges would stay word for word at that moment,
  even if none, and that it can take two requests. "Summarize" runs
  `/summary`, "New chat" runs `/new`, and "Keep going" runs `/summary later`,
  which keeps the conversation and closes the offer. Nothing goes to the model
  until "Summarize" is pressed. A conversation that starts at that size after
  a summary, by the turns it kept, isn't offered another. The offer is advice:
  a conversation that keeps going keeps every turn.
  The same model threshold drives the offer copy, the reply cost footer, and
  `/cost`. Because the check runs after a reply completes, a warning
  threshold does not guarantee that a large next request will fit inside the
  model's context window; context-window overflow errors remain mapped per
  provider only from documented API responses (§ Unified parameter set).
  If Telegram refuses the inline keyboard, tellm sends a dedicated text
  fallback that labels `/summary` (the extra request) and `/new` (free)
  and tells the user to keep going by simply sending their next message;
  it does not list `/summary later`, because Telegram links only the
  command word and tapping it could send bare `/summary`. Typed
  `/summary later` still works.
  The buttons work only while the offer is open and only on the keyboard
  message that made that offer (matched by chat and message id): a press
  closes it atomically before acting and removes the buttons, a reset
  across the send never opens stale buttons, a text-only fallback closes
  the offer with no active keyboard, and a new conversation (a summary,
  `/new`, or anything else that resets the chat) or a restarted process
  never lets an earlier offer's buttons act on a newer conversation; a
  stale press answers that the button no longer works. A typed summary that
  stores even one part retires the earlier keyboard. A typed choice that
  ends a full-chat pause also removes the old question's buttons. Telegram
  may leave the keyboard visible if the edit fails, but its choices have
  already expired. An offer that
  Telegram didn't take leaves the conversation un-offered, so it is made
  again after a later reply if the chat is still that large; tellm
  never re-sends a model request to recover a missing notice. A pressed
  summary that fails says so and loses nothing of the conversation;
  `/summary` tries again. With over 4 MiB of history, the offer also says
  that files and pictures in the older part carry over only as what the notes
  say about them.
- The ChatGPT plan has no token-triggered offer. OpenAI's compaction example
  gives a sample setting for server-side compaction, and the plan preview
  specifies no recommended threshold. A plan chat can still use `/summary`,
  and the size of its history brings the offer. Its provider's context and
  usage limits still apply.
- Other routes use each model's optional positive `summary_tokens` setting
  in `config.toml`, retaining 150,000 when unset (checked 2026-12-21).
  All five built-in API presets inherit 150,000 unless the owner sets a
  different value: Anthropic's server-side compaction defaults to 150,000
  input tokens; OpenAI's `compact_threshold: 200000` example configures
  server-side compaction rather than tellm's manual warning, while the
  OpenAI preset separately models GPT-6.3 Astra's 272K long-context price
  step in `[models.openai.price.long_context]`; Grok 4.7's long-context
  price step starts at 200K prompt tokens (500K window), leaving headroom
  at 150,000; and Gemini 4 Carbon and Neon (1M window) and Muse Wonder 1.0
  (1M window) have flat pricing and no documented compaction threshold.
  For local Ollama models, `ollama show` reports the model's maximum
  context length rather than what Ollama loads into memory; `ollama ps`
  shows the loaded window, which a `summary_tokens` value should stay below.
- A summary request that fails — including one the provider returned empty,
  stopped at its output limit before producing any text, or marked
  `incomplete` (cut off before finishing on any wire format) — leaves the
  conversation as it was and tells the user so, without making extra provider
  calls or storing a local cutoff notice as the next conversation's summary.
  After a refused research call, only the final answer can supply notes.
  Introductory text before the call never substitutes for an empty answer.
  What it cost joins the total. Both the incomplete-summary notice and the
  generic summary failure notice (which preserves the provider diagnostic)
  explain that running `/summary` again sends a new request that may incur
  another charge or use more plan quota.
- Every summary request, a second one or a smaller one included, first checks
  that the chat still wants it, as every request of a turn does (§ Research);
  one no longer wanted ends the summary without a notice.

### Full chats

A message that the conversation leaves no room in the model's context window
waits, and the chat asks what to do about it. The conversation stays as it is,
since a failed turn is rolled back.

- tellm knows a full chat by the errors that providers document for it (§
  Unified parameter set) and, on Ollama, before it sends anything (§
  Configuration).
- A provider may also turn a message down for the size or number of the files
  in the chat, or without saying that the chat is too large. So the error of
  any HTTP 400, 413 or 422 comes with the same question when the conversation
  takes at least half of the window. An eighth is enough when the message's
  text may take the rest, at three bytes to a token, or when it has a file;
  with a file, so are 4 MiB of history. For this decision, turns after
  the last measured size add one token per three stored bytes. The next
  measurement covers them. This estimate does not change the size used
  to check Ollama's window before sending. Twice `summary_tokens` stands in for a
  window that isn't known. A timeout, a dropped connection and any other status
  get the usual error reply.
- A message is too large on its own when no conversation goes along, or when it
  has, with the role and the saved facts, more words than the window has tokens.
  Making room can't help it, so it gets the error with a tip.
- When a summary kept no turn, its notes are the conversation. They count as
  text, together with the role and the saved facts. Where they take less than
  the shares above, a provider that turns a message down means the message
  itself. A summary can't make them smaller, so the question then has only the
  other two choices.
- The question is a reply to the message, with a button for each choice.
  "Summarize and answer" runs `/summary` and sends the message again. "Answer
  in a new chat" runs `/new answer`, which starts over and sends it there.
  "Don't send it" runs `/summary later`, which drops it. Only the new
  conversation created by `/new answer` inherits the waiting messages.
  A terminal reset during the choice or replay discards them.
  The question says how
  many exchanges a summary would leave word for word, which one it has no room
  for as far as the measured sizes tell, and whether the model had already
  worked on the message, such as before a research call. If a summary can't
  make room (§ Summaries), the first choice is left out.
- The answer quotes its message. If the provider turns it down again as too
  large, which costs nothing, and the summary has used only one of its two
  requests, the other one covers the exchanges it had kept, and the message
  goes out one last time. In any other case only the user has it sent again.
- When a summary fails, the conversation and the message stay, and a new
  question takes the place of the one whose button was pressed.
- The buttons follow the rules for those of an offer, and the question takes
  the place of an open one. Where Telegram refuses them, the question names
  `/summary` and `/new` instead. If it can't be delivered at all, the notice
  about the next message names them.
- The chat's worker holds the message as it does one that stopped at the plan's
  usage limit (§ Usage-limit pause), but the user ends this pause, not a timer.
  Later messages wait behind it and follow in order. `/summary` works as the
  first button. A new conversation drops everything that waits; after a switch
  to another model, that one answers all of it.

## Research

- A room model whose table names a `researcher`, another configured model,
  delegates web search to it. While the room's web search is on, its
  requests offer one built-in function, `research(brief)`, in place of the
  provider's own search tool, never both. The model calls it when it needs
  facts it can't state reliably: current, local or specific information.
  tellm sends the brief to the research model, which searches with its own
  provider's search, and returns the condensed findings as the call's
  answer. The room's model then writes the reply to the user. A turn that needs no
  search makes no call and never reaches the research model.
- Why: provider search on OpenAI Responses or Anthropic bills each search
  and bills the pages it retrieves as input tokens, once for every pass the
  model makes over them within the reply. Anthropic also keeps them in the
  history (`web_search_tool_result` blocks), where they are sent again with
  every later turn; OpenAI's `web_search_call` items carry no page content.
  A live run on 2026-12-12 showed the difference: after a reply with six
  searches, GPT-6.3 Astra's next request measured 8.8k tokens; after one
  with four, Claude Fable 5.2's measured 83.1k. With a research model,
  the conversation holds only the brief and the findings, a few hundred
  tokens, and the bulk of the search stays on the research model's side.
- The answering model never changes: the findings are the function's
  result, and only the room's model writes to the chat. This is one fixed function whose only
  effect is a web search by another configured model, not a tool system or
  model routing (see Non-goals).
- The research request: a fixed system prompt (`RESEARCH_SYSTEM` in
  `research.rs`) that names no reader: search the web for what the brief
  asks, with the brief as all there is; report the facts that bear on it
  with numbers, dates and units and the source of each; say where sources
  disagree, what is missing and how recent it is; findings, not advice or
  conclusions the sources don't state; under about 300 words; never invent
  a source or URL; write in the brief's language. The input is `Today is YYYY-MM-DD.` and
  the brief, so the system prompt stays byte-stable for caching. No history,
  role, memory or carried summary. The research model runs at its own
  configured `thinking` level (a room's `/reasoning` applies to the room's
  model) with its own web search on.
- Findings are the research model's text, cut at 12,000 characters since
  they are replayed with the conversation. Where the research model's wire
  format reports cited sources (the `url_citation` annotations of OpenAI
  Responses `output_text` and Gemini Interactions `model_output`, and the
  `web_search_result_location` citations of Anthropic text blocks, checked
  2026-12-12 against developers.openai.com, web search guide, Google's
  Interactions API reference and platform.claude.com, web search tool), up
  to eight are listed under them as Markdown links. Findings written
  without a search are marked so.
- Citations: OpenAI asks that an interface showing web results, or
  information from them, "show inline citations as prominent, clickable
  links" (checked 2026-12-12, developers.openai.com web search guide), and
  Anthropic that API output shown to end users include citations to the
  original source (checked 2026-12-12, platform.claude.com web search
  tool). The
  function's description asks the room's model to cite the sources it uses
  inline as Markdown links. A reply that links none of the turn's sources
  gets a `Sources:` line with up to eight links; a source counts as linked
  when the reply holds its URL without the query, since models drop
  tracking parameters. The turn's sources are those the research model
  cited and, on Responses and Anthropic, those the room's model cited from
  its own provider's search, so a turn without a research model gets the
  line too. That matters for Claude, whose citations come beside its text,
  not in it; OpenAI models link what they cite. Gemini's grounded replies
  get no line: Google's terms tie showing grounded results to its Search
  Suggestions, not to a list of links (checked 2026-12-12,
  aistudio.google.com/docs/terms). Only the delivered copy carries the
  line, like the cost line, so the stored turn keeps the model's own text,
  and a summary, whose text starts the new chat, gets none.
- Each call starts fresh: the research model keeps no state, and calls of
  one reply run in parallel. The function's description tells the room's
  model to make each brief self-contained, to state in a follow-up what is
  known and what is missing, and to include only the personal details the
  search needs. Follow-ups go straight from the room's model to the research
  model within the turn.
- Limits: three research calls per user message, which the function's
  description states. A call over the limit, one whose brief can't be read,
  or one naming another function gets a fixed answer instead. The room's
  model gets at most five requests per message; one still calling research
  at the fifth fails the turn. Every call is answered: a call stored without
  its answer would make every later request of the conversation fail.
- Failures: a research call that fails, for example because the research
  model's key ran out of credit, is answered with a note naming only the
  kind of failure (a usage limit, a brief over the research model's
  context window, a timeout or service failure, or another error) and
  asking the model to answer from what it knows and say it couldn't check
  current sources; the turn goes on, and the cost line says the research
  failed. The provider's error text goes only to the log, since the note
  is stored and sent to the room model's provider on every later request. An error from the room's model fails the turn as usual, and
  nothing of it is stored.
- One turn: every request of the turn and every answer are stored as one
  turn of the history, so a summary never splits them. The
  reply's text is each request's text, joined by a blank line. Before each
  request to the room's model, the first one included, and before each round
  of research, tellm checks that the chat still wants the turn (no reset,
  revocation or shutdown meanwhile, such as while Ollama loaded the model);
  if not, it stops without sending the request, and the generation guard
  applies at commit as for any turn.
- History: the calls and answers are stored in the room model's own shape
  (Responses `function_call` and `function_call_output` items; Anthropic
  `tool_use` blocks in assistant messages and `tool_result` blocks in user
  messages) and replayed verbatim. A request that doesn't offer the function, because web search is
  off or the model's `researcher` was removed from the config, sends them
  through the wire-format crate instead, which rewrites each exchange as an
  assistant message holding its brief and findings. On Anthropic the
  rewrite merges the assistant messages it leaves side by side, so roles
  still alternate, and removes every thinking block, which the changed
  messages would invalidate; the `/websearch` toggle has removed them from
  the stored history already (Notes). The stored history keeps
  the calls, so turning web search back on replays them as they were, and
  the rewrite is the same on every request, so the prefix stays cacheable.
  The OpenAI docs don't say whether a call to an undeclared function may be
  replayed, so tellm never sends one, on either wire format.
- Privacy: the brief goes to the research model's provider. The role, memory
  facts, carried summary and history do not. tellm logs research counts,
  searches and durations, never briefs or findings.
- Scope: a room model on the Responses (OpenAI, xAI, Meta) or Anthropic
  wire format may name a researcher; the research model may be any model that can search the
  web (not chat-completions) and has no researcher of its own.
- The research model's provider's terms govern how its results may be
  reused, including passing them to another provider's model. Which model
  researches is the user's choice in `config.toml`.
- `/websearch` and its status say `on (research by KEY)` when the room's
  model has a research model.

## Runtime model (ported from console-chat-gpt)

- Long polling (`getUpdates`, modest timeout so terminal controls stay
  responsive). Revoked authentication (HTTP 401) and polling conflicts
  (HTTP 409, distinguishing a competing `getUpdates` poller from an active
  webhook when Telegram's response permits it) stop the poll loop cleanly
  with an actionable error instead of retrying forever. Explicit HTTP 429
  flood control honors Telegram's `parameters.retry_after`; transient
  failures use capped exponential backoff with jitter (2s to 30s) that
  resets on the next successful poll. Offsets are preserved across errors,
  and retry waits run inside `tokio::select!` so terminal controls
  (`reset`, `exit`, `quit`) and shutdown stay immediately responsive.
- **Strictly ordered execution per chat via one tokio task per chat**
  (decided 2026-07-04; idle tasks are reaped). Each chat's bounded queue
  (32 messages) and retirement state share one synchronized inbox: an
  idle task retires atomically only when its inbox is empty, so a message
  arriving at retirement keeps that single worker owning the chat
  (preserving in-flight work, queued messages, cancellation handles, and
  any pause). Successful enqueues increment the room's
  waiting count atomically before the worker can consume them, once each
  for fresh, normal, and replacement sends. Worker inbox-close and
  registry-removal guards are constructed before spawning and moved into
  the task future without holding the worker-registry lock across spawn,
  so aborting a worker even before its first poll still releases its
  queued messages, zeroes its waiting count, resolves its completion
  signal, and removes its registration. When a worker has retired or
  been cancelled, the next message starts a replacement task that waits
  for the old one to end; cancellation reaches every live task for that
  chat, and shutdown aborts and joins all of them. When a room backs up
  behind a slow turn, further messages are dropped with a busy notice
  instead of blocking the poll loop for every other chat. At most one
  busy-notice send may be outstanding per room.
- Chats that are not allowed have no worker. The poll loop checks their
  `/pair` code itself, so attempts count in update order, and hands the
  save and the reply to a separate task; their hints are sent the same way.
  Nothing an unknown chat sends makes the poll loop wait on Telegram or disk.
- After each committed reply, the chat's worker checks the conversation's
  budget (§ Summaries) before it takes the next message, and offers to
  summarize the chat into a new one when it is due.
- Forum topics: a group with topics is still one room with one
  conversation, but everything sent while handling a message from a topic
  (`is_topic_message` with its `message_thread_id`) goes to that topic,
  typing included, so answers appear where the question was asked.
  Messages in the General topic, or replies outside topics, go to the chat
  as usual.
- A reply quotes the message it answers when more messages wait in the
  room's queue behind it, so it is clear which one it answers; otherwise it
  is a plain message. Each worker counts the messages queued for it that it
  hasn't started (an album or split text counts as its parts). Only the
  first message of a long or multi-part reply quotes.
- In-memory conversations; **room settings persist** across restarts
  (model pin, mode, role, optional thinking override, web-search toggle,
  image-generation toggle, cost-line toggle, memory toggle) in `config_dir()/rooms.toml` — runtime state
  deliberately separate from the user-owned config.toml. If a room has no
  `thinking` entry, it uses the selected model's `config.toml` thinking value;
  `/reasoning default` clears the room override. Conversations don't persist.
- Modes: `chat` (multi-turn) and `message` (stateless per message). Message
  mode requests never send prior history, but the runtime keeps the latest
  exchange in memory so switching back with `/mode chat` can continue from the
  last message-mode reply.
- Runtime command mutations are serialized through the same per-chat queue as
  model turns. `/model` and `/role` reset that room's in-memory history so
  provider-native opaque state is not replayed under a different model or
  system prompt; `/model unpin` does the same even if the effective wire format
  does not change. `/websearch` keeps the conversation: it changes the tool
  list, not the instructions, so it only triggers the opaque-state repair
  described in § Opaque provider state (and, with a research model, the
  research rewrite described in § Research). Terminal `reset` clears all in-memory
  histories while keeping room settings. Monotonic room generations prevent an
  older in-flight result or rollback from repopulating reset or revoked state.
- The `model_turn` boundary converts Telegram text, photos, files, voice
  notes, audio and video into core content parts. Downloads accept files up to
  20 MiB; Telegram gives bots none over 20 MB (checked 2026-12-22 against
  core.telegram.org/bots/api#getfile). Declared oversize files are rejected
  before download; unknown-length bodies are read incrementally and stopped at
  the same limit. One item of an album that can't be sent stops the whole
  album, so nothing is left out unsaid. A command in a caption skips the
  file. The chat gets a notice about the unused file unless the command
  was rejected or requested shutdown.
- A reply carries the message it replies to, in every kind of chat and mode:
  that message's text or caption, each line after `> `, under a heading that
  says whose it is ("Replying to your earlier message:" for the bot's,
  "Replying to my earlier message:" for the sender's own, otherwise "Replying
  to NAME:"), then its photo or file, downloaded again under the same limits,
  then the reply. A rich message, as the bot's replies are, has no text:
  Telegram returns its content only as `rich_message` blocks (checked
  2026-12-21 against core.telegram.org/bots/api#richmessage and the Bot API
  server's Client.cpp). The quote shows their plain text, a blank line between
  blocks: list items after their labels, table cells with ` | ` between them,
  a media block by its caption, and no buttons. A quoted message of the bot's
  loses its cost line or ChatGPT plan footer, so the model never sees its own
  bill. With no photo or file between them, quote and reply are one text. A
  reply with no text of its own but a photo or file puts "My reply:" before
  its own, so the two don't run together. The quote is part of the turn: chat
  mode keeps it in the history like the rest of the message, and a quoted
  photo costs its image tokens again. A quoted file that is too large fails
  the turn ("quoted photo is too large …"). Telegram sends only the one
  replied-to message (checked 2026-12-21 against
  core.telegram.org/bots/api#message), so a reply to one item of an album
  carries that item alone. A replied-to service message adds nothing. A reply
  to a message in another chat or forum topic (`external_reply`) carries what
  Telegram shows of that message: its author, its photo or file, and of its
  text only the part in `quote`, which Telegram fills in itself when the user
  selects none (checked 2026-12-22 against
  core.telegram.org/bots/api#externalreplyinfo and #textquote). When it shows
  none of these, the chat is told to forward the message instead, and nothing
  is sent. The update log shows the quote's shape, as in
  `input=text(12)+reply(photo+caption(42))` or
  `input=text(4)+reply(rich(310))`.
- A message, or a replied-to one, may hold something that is neither text nor
  a file: a sticker, poll, location, contact, checklist, dice roll, game,
  story, giveaway, invoice, paid post or widget (checked 2026-12-22 against
  core.telegram.org/bots/api#message). No model gets it, so the chat is told
  and nothing is sent: a caption under a paid post would be billed without
  what it is about. A shared group is told only when the message is addressed
  to the bot. Service messages stay ignored.
- Albums are one turn. Telegram delivers photos or files sent together as one
  message per item sharing a `media_group_id` (2-10 items, checked 2026-11-27
  against core.telegram.org/bots/api#sendmediagroup). The room's worker
  gathers the items that follow the first in its queue, each within 1 s of
  the last and up to 10, into one turn: every caption, then every item in
  order. A message that arrives right after the album is answered after it.
- A long text that a Telegram app split is one turn. The apps send a text
  over the message length limit as several messages, and the Bot API marks
  nothing about it (checked 2026-11-28 against the apps' source: Telegram
  Desktop cuts at the best break in the second half of its limit, 4,096 or
  8,192 with Premium; Android at most 300 characters before 4,096; iOS at
  the last line break or full stop before 4,096). So a text message of at
  least 2,000 UTF-16 code units, the unit Telegram counts, may be a part:
  the worker waits up to 2 s for the next, and a text message from the same
  sender in the same forum topic dated within 2 s of the part before it
  joins, after a line break (a message sent on behalf of a chat has no
  sender, since every anonymous admin shares its placeholder, so it never
  joins),
  while every part so far is that long. Shorter messages never wait.
  Button presses always run separately, even when their command arrives
  immediately after a long message. A part
  starting with `/` joins as text, and a long command such as `/role` is
  joined the same way. A part that arrives later, or an iOS first part
  shorter than 2,000, is still answered on its own. The log line shows the
  joined text as, for example, `input=text(5100,2 parts)`.
- Edited-message updates are deliberately ignored so correcting a Telegram
  message cannot silently trigger a second billed model call.
- Buttons: each button's callback data is the command it stands for, such as
  `/model claude` (at most 64 bytes; checked 2026-11-28 against
  core.telegram.org/bots/api#inlinekeyboardbutton), and `getUpdates` asks for
  `callback_query` updates. A press counts only while its message shows a
  button with that data (`message.reply_markup`): Telegram warns that a press
  can bring data none of the message's buttons has (checked 2026-12-22 against
  core.telegram.org/bots/api#callbackquery), and it sends the keyboard with
  the press unless the message was deleted. A press in an approved chat is
  queued for the chat's worker as a message with that command from the
  presser, so it runs in order and under the same rules as the typed command
  (a shared group's owner-only commands, owner gates, pins). It is answered in
  the press itself where it can: a refusal shows only to the presser, as a
  dialog. A choice that changes something removes the message's buttons, which
  would be stale, and replies as the command does. Pressing the checked choice
  (a model, a mode or a reasoning level) keeps it: the buttons go away and
  only the presser sees a brief "Keeping …". A menu stays in the chat, so a
  button that would clear the conversation (another model, message mode,
  "Clear role") works only on a menu sent since the conversation last changed;
  the room keeps the id of the first such menu in memory, and later ones have
  higher ids. On an older menu, or one from before a restart, it is refused
  with the command that brings a new one, and the old buttons go away. With no
  conversation and no carried summary, as always in a shared group, there is
  nothing to lose, so the model and mode buttons still work; "Clear role"
  doesn't, since another role may be set by then. A press in a chat that
  isn't approved, or of a button the message doesn't show (any more), gets
  "This button no longer works." The model picker has a button per model, two
  to a row, the current model checked; a key too long for the callback data is
  left out.
- Choices for bare commands: Telegram's command menu, and the `/command` links
  in a message, send a command without arguments, and the Bot API offers no
  way to put a command into the input field for editing instead (checked
  2026-11-29 against core.telegram.org/bots/features#commands). So a bare
  command that sets something from a fixed set answers with its choices as
  buttons (`src/buttons.rs`): `/mode` shows chat and message, except in a
  shared group, which is always in message mode; `/reasoning` shows
  `default (LEVEL)`, naming the model's own level, and each level, three to a
  row; `/cost` and `/memory` add one button that turns the cost line, or the
  room's memory, the other way; `/forget` shows a button per saved fact,
  numbered, with its first 48 characters. Its command names the fact by a hash
  of its text (`/forget id:HASH`), not by its number, which shifts with every
  fact removed: finding and removing the fact is one locked edit of memory.md,
  so a second press, a press of another button of the same list and an edit
  made since never remove a different fact. A fact written twice by hand loses
  one copy per list. A number is accepted only typed; a button that carries
  one comes from an earlier version and is refused. If Telegram refuses the
  buttons, the facts go out as a numbered list. Bare `/websearch` and
  `/imagegen` already toggle, and bare `/ollama` unloads, its only action.
- Reply prompts for free-text arguments (`src/prompts.rs`): bare `/role`
  shows the role, and bare `/remember`, `/allow` and `/deny` ask, with a
  question as the message's last line ("Reply to this message with …") and
  `force_reply` with an input-field placeholder (checked 2026-11-29 against
  core.telegram.org/bots/api#forcereply), so Telegram opens the reply
  interface. In a group the prompt answers the command that asked and sets
  `selective`, so the interface opens only for its sender; privacy mode
  still delivers replies to the bot's messages. When a role is set,
  `/role`'s prompt also carries a "Clear role" button (`/role clear`): an
  inline keyboard with its own `force_reply` (Bot API 10.3, checked
  2026-11-29 against core.telegram.org/bots/api#inlinekeyboardmarkup), which
  has no placeholder and no `selective`, so a shared group gets the plain
  prompt and types `clear`. If Telegram refuses the keyboard, the plain
  prompt goes out instead. Pressing Clear when no role is set only closes
  the button ("No role is set."), so the conversation goes on. A text reply to a message
  from the bot (getMe id) whose last line is one of the questions runs that
  command with the reply as its argument, as if its sender had typed it, so
  the owner gates and a shared group's rules apply, and a long reply that
  arrives split is joined first. Recognition needs no stored state, so a
  prompt still works after a restart. A reply that starts with `/` is
  handled as the command it is. If Telegram refuses the prompt, its text
  goes out as a normal message, which can still be replied to. `/pair` gets
  no prompt: a chat that isn't approved gets only the one-time hint.
- Reply formatting: tellm parses the Markdown of every text it sends itself
  (`crates/tellm-telegram/src/rich.rs`) and gives `sendRichMessage` typed
  `blocks`, never Markdown or HTML source. Telegram's rich Markdown takes any
  HTML tag, so text a model wrote or copied could otherwise add buttons that
  run tellm's commands, or media that Telegram fetches from any address
  (checked 2026-12-22 against core.telegram.org/bots/api#rich-markdown-style).
  Headings, emphasis, lists, tables, quotes, code, formulas, footnotes and
  `<details>` keep their form. A details block with no body shows its
  title as a paragraph. Simple tags such as `<br>` and `<sub>` work,
  and a line break stays one. A link leads only to a web, mail or phone
  address, a picture becomes a link to open, and any other HTML shows as the
  text it is. What Telegram links by itself in any message (commands,
  mentions, bare addresses) stays tappable, since a tap does what the text
  says. Each message stays within Telegram's limits: more than 500 blocks
  become another message, formatting nested deeper than 16 levels is dropped,
  and a table wider than 20 columns shows as its Markdown. No format shows a
  link preview. The stored history keeps the model's text as written.
- Delivery: `sendRichMessage` → HTML `sendMessage` → plain text, with
  chunking at 32000/3900 chars. A plainer format follows only a definite
  refusal it can fix, and only for the refused part: HTTP 404 from an older
  self-hosted Bot API server without the method, or HTTP 400 whose
  description names the content (its markup, links, length or blocks). The
  Bot API server also answers 400 for missing rights, closed topics and
  unknown chats (`fail_query_with_error` in Client.cpp of
  github.com/tdlib/telegram-bot-api, checked 2026-12-22), so a 400 that names
  access, a reply target, or nothing tellm knows, is final, like 401,
  403, 409, rate limits,
  timeouts and 5xx. Choices
  (the model picker, a group's private or shared marking, the summary
  offer) and reply prompts fall back to plainer text only on explicit HTTP
  400 Bad Request descriptions naming the keyboard, button, markup, or
  prompt fields (checked 2026-12-21 against core.telegram.org/bots/api),
  never on unrelated 400s, rate limits, timeouts, or 5xx. Non-2xx Telegram
  HTTP responses are parsed for structured `error_code`, `description`,
  and `parameters.retry_after` (checked 2026-12-21 against
  core.telegram.org/bots/api#making-requests and #responseparameters). On
  explicit HTTP 429 flood control with a bounded `retry_after` (up to
  30s, at most 3 retries), tellm honors the server wait with cancellable
  retries of only the rejected part, preserving topic routing, reply
  metadata, and attachment order; longer waits fail immediately. Terminal
  `reset` clears all in-memory histories and suppresses unstarted send
  attempts and sleeping 429 retries for pre-reset replies, summaries,
  summary failure notices, and summary offers without aborting chat workers
  or disturbing queued Telegram command order. Timeout, 5xx, and malformed-body failures are
  reported as uncertain delivery without replaying earlier parts, falling
  back, or re-running the model, while committed history and cost remain
  recorded once. Partial delivery failures across text chunks or media
  parts report that part of the reply had already been sent without
  claiming an exact part count, and shared-group standalone delivery
  errors state that the reply is not saved to chat history rather than
  claiming saved history. A post-reply summary offer failure is logged
  without turning an already-delivered reply into a delivery error.
  Generated images preserve their provider MIME type when uploaded.
  Telegram transport and API errors strip token-bearing request URLs and
  redact any echoed bot token before the error can reach logs or
  operator-facing output.
- Shutdown (terminal `exit`/`quit`, Telegram `/shutdown`, SIGINT/SIGTERM)
  stops polling, marks every room worker cancelled, aborts and joins them, and
  only then performs Ollama unload/child cleanup. Draining provider turns could
  block exit for minutes, while unloading before their futures are gone can
  immediately reload a model. Closing stdin merely disables terminal controls;
  it does not stop a daemonized runtime. It also ends any terminal key
  prompt, and from then on `/model add` replies at once that no key can be
  entered there and to run `tellm secret set NAME` instead. Only the tellm-started Ollama child
  gets automatic graceful cleanup (see § Configuration).

### Telegram commands (v1)

`/new`, `/summary`, `/id`, `/mode`, `/model` (incl. `pin`/`unpin`/`add`, owner-gated), `/role`,
`/reasoning`, `/websearch`, `/imagegen`, `/cost`, `/memory`, `/remember`,
`/forget` (the three memory commands owner-gated), `/allow`, `/deny`, `/pair`,
`/ollama unload` (owner-gated), `/group` (setting it owner-gated; see
§ Shared groups), `/shutdown` (owner-gated), `/help`.
Dropped as waste:
`/webfetch` (fold into websearch decision later), assistants, AI-managed mode,
MCP tooling.
Menu and help: one list in `menu.rs` decides which commands apply in a room
for a viewer, and feeds both the Telegram command menu (the "/" button) and
`/help`, so they never disagree. Other members of a shared group get `/id`
and `/help`; a shared group shows no `/new`, `/summary`, `/mode` or memory commands;
`/websearch`, `/imagegen` and `/ollama` show only when the room's
model has them; `/remember` and `/forget` only where memory is on;
`/summary` only in chat mode; owner commands only to owners. A command left
out still works when typed. tellm sets the menus with `setMyCommands`
(checked 2026-11-28 against core.telegram.org/bots/api#setmycommands and
#determining-list-of-commands): for unapproved chats the default scope
holds only `/pair`; each approved chat gets a `chat` scope for everyone in
it, and a group a `chat_member` scope for each owner. Menus are set at
startup, after approval, and after each command or button press in the
chat; one that hasn't changed since tellm last set it isn't sent again. A
revoked chat's menus are deleted, so it falls back to the default.
Known commands accept Telegram's group form (`/cmd@BotName`); commands
addressed to a different bot are ignored. An unknown command (a name of
Telegram's command shape: 1–32 letters, digits or underscores, such as a
typo) gets "Unknown command /NAME. Send /help for the list."
instead of a billed model reply that answers the command as if it were a
question. Text that only starts with `/`, such as a path, stays model input.
`/start`, which Telegram sends when someone first opens a direct chat with the
bot, works as `/help` in a direct chat; in a group it is most likely another
bot's, so it stays unknown there.
Argument semantics: `/new` starts a new conversation; `/new summary`
works as `/summary`, which carries a summary of this one into it
(§ Summaries) and ignores arguments except `later`: `/summary later`, the
"Keep going" button under tellm's offer, keeps the conversation and closes
the offer; `/new answer`, a button under tellm's question about a full chat,
starts over with the message that waits (§ Full chats); any other `/new`
argument is refused, so a mistyped `summary` never ends a conversation. `/id`
replies with the current Telegram chat id,
`/mode [chat|message]`, `/model [key]` (the model the room already uses
changes nothing, so the conversation goes on), `/role [text]`
with `clear|off|none|reset` clearing the role, `/reasoning
[default|off|low|medium|high|max]`, `/websearch [on|off|status]` (no argument
toggles; with a research model it says `on (research by KEY)`), `/imagegen [on|off|status]` (no argument toggles), `/cost
[on|off|status]` (no argument or `status` shows the conversation's running
cost, token breakdown, cache hit rate and size; `on`/`off` shows or hides
the cost line under each reply; unset, it is on except in a shared group),
`/memory [on|off|status]` (no
argument or `status` lists the saved facts with numbers, the characters used,
whether memory is on in this room, and the file's path; `on`/`off` sets the
room's memory setting),
`/remember [TEXT]` (whitespace and line breaks collapse to one line; a fact
already saved, ignoring case, is not added twice; no argument asks for the
fact), `/forget [N]` (`#N` also
accepted; no argument offers a button per fact),
`/ollama [unload]` to unload local Ollama models invoked by this tellm process,
and `/allow [CHAT_ID]` / `/deny [CHAT_ID]` from any owner (no argument asks
for the id), and `/pair CODE`.
If a chat's `[telegram.chats]` entry names a `model`, that model is the
locked room model: `/model` shows the pin, `/model KEY` refuses, `/help`
notes the pin, and any stored `rooms.toml` model selection is ignored for that
chat. Plain `/model KEY` is intentionally lighter-weight: it writes the room's
selection to `rooms.toml` and leaves the entry unpinned. Use `/model pin
KEY` only when a Telegram room should always be locked to that model across
restart and local room-setting changes. `/model unpin` clears only the pin:
the chat stays approved. A pin naming a model that isn't under `[models]` is
a config error at startup. A stored selection whose model is no longer in
config.toml (removed or renamed) is ignored the same way: the room uses
`default_model`, and `/model` shows it as the default, until a model with
that key is configured again.

## Private Council

The optional `council` Cargo feature adds one Telegram command in
`src/runtime/council.rs`. Published binaries leave the feature off.
The private installation uses `cargo build --release --features council`
and a separate `council.toml` in tellm's config directory. It contains
`binary` (absolute path to the installed Council executable),
`owner_user_id` (one Telegram user id) and `chat_ids` (explicit list of
room ids). A missing file leaves Council disabled. The executable,
subscription sign-ins and Council's own settings stay outside tellm.

The user must also be a current bot owner and the room must be approved
and either that user's direct chat or a group explicitly marked private.
Everyone in a private group can read its replies. Check the user and
room on every command and button, including the age check for privileged
commands. The menu and help apply the same user and room restrictions.
Only a typed command or its buttons can start work. Regular text and model
output never trigger Council.

- `/council QUESTION` prepares a deep review. Reply with `/council` and
  an optional focus to use selected text or one Telegram text document.
  The decoded source, including its heading and any caption, must fit in
  4 MiB. No implicit chat context, memory file, filesystem paths or model
  tools are shared. Every other word after the command is part of the
  question. Only a bare `/council` or `/council help` opens the menu.
- The menu spends nothing. It offers the latest complete model answer in
  this conversation and topic, a draft from a chat with context and the
  last three reviews here. Freeze the answer shown in the menu even if
  another answer arrives before selection.
- **Draft from chat** asks the room model for a neutral, standalone
  question. This is one metered request on a snapshot of the conversation,
  including its carried summary. It uses no room role, memory block,
  search, research or image tool. Its cost joins the room total. Its
  text stays out of history. Show the complete draft as plain text and
  require approval before sharing it with participants. All three are
  eligible, including the model that drafted the question.
- When reviewing a model answer, remove its usage footer. Remember the
  actual configured model name for the last 256 delivered text chunks
  by chat and Telegram message id, across model switches. Ask the owner
  to identify an unknown author. Exclude only the matching Council
  model, allowing for Council's effort suffix. A different model from
  the same provider still gets all three reviewers.

**Approval.** One message answers the request at once and changes in place
from the check of the reviewers to the plan and then to the progress. Run
Council's non-generating `doctor` before selecting participants. It checks
readiness, isolation and what is left of each plan. Its `format` number has
to be the one tellm was built for. Otherwise say which of the two to update
and start nothing. With fewer than two participants, say who is absent and
offer another check. Otherwise preview
`run - --flow deep --by MEMBER --dry-run`. The plan shows the question or an
excerpt of the source, the reviewers, who is absent and why, the writer, the
highest number of calls, how long the latest reviews took and what is left
of each plan. Only **Start review** spends anything. The writer is
preselected, the last one used if available, and choosing another only
changes the plan. Start checks availability, model, effort and the estimate
again. Any change needs a new approval. Each version of the message has its
own buttons, so a late tap on the replaced plan only says that it changed.

**Usage limits.** Show the tightest window of each reviewer with its reset
in the computer's local time. Those numbers change all the time, so an
approval doesn't depend on them, and nobody publishes how much a review
uses. A member whose included usage is spent sits out until it resets, even
if paid credits could cover more. Without a report from the provider, a
limit that stopped a call is remembered for 30 minutes. The same goes for a
reached limit whose reported reset has already passed. A report always takes
precedence over what tellm remembers.

**Running.** The review runs in a process of its own session, so neither a
restart of tellm nor Ctrl-C in its terminal ends it. `council-run` in the
config directory, readable only by the user's account, holds its question,
source, progress and result until the result is delivered. The process keeps
a kernel lock on its result file. The lock, not the saved process id, says
whether it still runs, so tellm never signals an unrelated process.
`council-state.json` holds the running review, up to 32 session references
with their titles, what they wait for, the last writer, usage limits and
recent durations. Nothing starts while that file can't be written. If a later
write fails, tellm tries again every 15 seconds and when it ends.

- Follow only Council's public progress lines on stderr: the session id, the
  stage and the count of saved replies. Never show other diagnostics.
- Say when a full review takes longer than the latest ones did, once there
  are three to compare it with.
- **Stop** asks for confirmation first and says how many replies are lost.
  Finished replies stay saved. A review is also stopped after 150 minutes,
  not counting time the computer sleeps.
- `/council` in the same chat and topic brings the progress to the end of the
  chat. Only one review runs at a time. Another chat learns that one is
  running, but not where or about what.
- `/new`, a terminal reset and another model, role or mode leave the review
  and past results alone, because none of them depend on the conversation.
  Only a draft still being written is dropped, with a notice.
- Revocation, migration or switching the group to shared stops the review
  and forgets the room's results without a word. The follower also checks the
  room before every message.

**Result.** The end of a review is always a new message, because an edit
notifies nobody. The review counts as running until Telegram accepts that
message. tellm retries, also after a restart, without new model calls. Only
an answer that rules out this chat (400 or 403) ends that, because one closed
chat would keep every other from a review. The progress message then points
to `/council`, which still has the result.

- Send one plain-text message with the `summary` of the chosen writer's
  current synthesis, plus concise coverage and dispute warnings. Use
  unresolved flags after reassessment. Council asks for the short answer
  in its synthesis prompt. If it is missing, show an excerpt of the full
  synthesis instead of paying for another call. Keep the message within
  500 words and reserve room for Telegram's keyboard fallback. Never send
  the rounds or the next-step advice automatically.
- The full synthesis, individual answers and full debate are separate text
  downloads. Each reads the public `show` view without model calls and sends
  one generated UTF-8 document. Only completed replies with valid blind
  labels can appear. Defenses retain answer labels. Reviewers have separate
  labels and only some may reassess. No identities, prompts, paths or
  diagnostics are added to these files.
- An unfinished review says where it stopped and gives recognized reasons
  only. Name the affected member when Council names them for that stage. A
  failed reassessment gives the reason without a name, because the name would
  say who objected. A continued review that failed before it asked anyone
  never repeats the reasons of an earlier run. After a usage limit, run `doctor` to learn when it resets.
- **Continue** shows its highest number of calls and appears only for a
  supported `next_step`. It runs `run --from ID --flow deep --by MEMBER`,
  which reuses completed work. Keep the original writer while review rounds
  remain. If only the synthesis is missing and Council asks for a writer,
  offer every original reviewer, those with a recent usage limit last. Check
  the public view, the number of calls and the required model settings again
  before spending. Never execute a returned hint or command, and never
  continue or retry a model call without a tap. No application, deletion,
  arbitrary local files or Git operations are exposed.
- **Continue at a time** replaces that button while a limit of someone it
  needs is reached and its reset is known. The tap approves the calls named
  in the message for that time. The review then waits in
  `council-state.json`, also through a restart, with a button to call it off.
  tellm compares the clock every 15 seconds, because the computer can sleep
  past the reset, and starts a minute after it unless another review runs.
  It first makes the checks of Continue and needs a report of every limit
  involved. If one can't be read, isn't over or a reviewer isn't ready, it
  looks again every five minutes, 12 times at most. Another number of calls
  or a reset more than an hour later than approved ends the wait at once. A
  wait that ends without a review says so in a new message and spends
  nothing. If the limit is over by the time of the tap, the review continues
  right away.
- An approval counts once. It is used up in `council-state.json` before the
  process starts, and as soon as a wait ends. From then on only its message
  is owed, which is tried again until Telegram takes it, whatever the limits
  say by then. After a crash in between, tellm says that the review may have
  continued instead of starting it again. If calling off a wait can't be
  saved, the message says that a restart could bring it back.

Buttons under progress and results carry a fixed operation with typed
arguments, so they work after a restart for as long as the message exists.
Check the user, room and topic on every press and look up the session among
this room's reviews. Choices that contain a question stay in memory, bound to
their message and plan, and are gone after a restart. Each press counts once.
Short requests run one at a time in the background and leave the room worker
free. The CLI runs directly with fixed operations, typed participants,
validated session ids, questions on stdin and generated private source files.
JSON reports from `show` and reviews are limited to 64 MiB, other responses
to 16 MiB. Never read Council's private state or relay raw process
diagnostics to Telegram or logs. Tests use samples in
`src/runtime/council/contract`, copied from Council's `tests/contract`.

## Access control (ported + hardened)

- Default-deny with **per-room, re-armable pairing**: any contact from
  an unknown chat — a message, or the bot being added to a group (heard via
  `my_chat_member`) — arms a 6-digit code for THAT room, printed to the
  terminal only (never sent over Telegram) and announced with the group
  title. `/pair CODE` typed in the room approves it. A group the bot was
  added to that isn't approved within one code lifetime (10 minutes) is
  left with `leaveChat` (checked 2026-11-28 against
  core.telegram.org/bots/api#leavechat), so it never stays in a group
  nobody claimed. Constant-time compare,
  10-minute per-room rotation, per-chat 5-attempt / 5-minute lockout.
  Because every chat has its own code and lockout, an attacker who opens
  many chats would otherwise get guesses in proportion to them, and a match
  makes the guesser an owner. So wrong codes also spend one process-wide
  budget of 20: once it is spent, pairing is off in every chat — even the
  right code is refused and no new codes are armed — until tellm restarts.
  The console logs this once. Owners still add the bot to groups without a
  code, so only pairing a new owner or a stranger's chat waits for the
  restart. That bounds an attacker to 20 guesses (one in 50,000) per
  process. Approving one room never disables pairing for others. Unknown chats get
  one hint containing the chat id, the /pair instruction, and the /allow
  alternative.
- **Owner users**: completing a code pairing records the pairing
  user's Telegram id in `telegram.owner_user_ids`. A message sent on behalf
  of a chat (an anonymous admin's, or a linked channel's post) carries the
  chat in `sender_chat` and a placeholder user in `from` that every such
  chat shares (checked 2026-12-18 against core.telegram.org/bots/api#message),
  so it has no sender, and neither has a bot's: its `/pair` approves the
  chat, records no owner and says so. When a recorded owner
  adds the bot to a chat (`my_chat_member.from`, never a bot), the room is auto-approved
  and receives the model picker immediately — one pairing code per bot
  lifetime, not per room. Unknown adders still get the per-room code gate.
  An add is a change from absent to present: `old_chat_member` and
  `new_chat_member` (checked 2026-11-28 against
  core.telegram.org/bots/api#chatmemberupdated) are compared, so a change
  while the bot stays in the chat, such as becoming an admin, sends nothing.
- An owner's own direct chat (chat id equals the sender's user id, which
  is in `owner_user_ids`) is approved on its first message without a code,
  like a group an owner adds the bot to; it gets the room setup and the
  message is answered.
- **Migration**: when a group becomes a supergroup it gets a new id (as
  when topics are turned on), and Telegram sends service messages to both:
  `migrate_to_chat_id` in the old chat, `migrate_from_chat_id` in the new
  one (checked 2026-11-28 against core.telegram.org/bots/api#message).
  Whichever arrives first moves what tellm keeps for the group to the new
  id: approval, private marking and model pin in `config.toml`, the room in
  `rooms.toml` with its conversation, and the menus. The other finds the old
  id no longer approved and does nothing.
- **Removal**: when the bot leaves or is removed from an approved chat, the
  chat is revoked as `/deny` does it (below), so adding the bot back starts
  over: pairing or owner approval, shared by default, a fresh room.
- **Privilege belongs to users, not chats.** There is no
  `admin_chat_ids`. `owner_user_ids` is the single privilege concept:
  recorded on code pairing (console access = ownership proof), checked
  against the message's sender on every privileged command (`/allow`, `/deny`,
  `/shutdown`, `/ollama unload`, `/model pin|unpin|add`), valid from any chat
  the owner is in. This closes the group-admin hole (group members inheriting
  chat-based privilege) and makes owner-stranding via `/deny` structurally
  impossible. Caveat: a message sent on behalf of a chat has no sender, even
  if an older pairing saved its placeholder as an owner, so owners must post
  non-anonymously (or use a private chat) for privileged commands.
- After approval the room replies with its current model and the /model /
  /model pin next steps, with the model picker's buttons under it; a shared
  group is then asked who will use it (§ Shared groups). While privacy
  mode is on (getMe's `can_read_all_group_messages` is false; since Bot API
  10.5 getMe returns a `BotFullInfo` that carries it, checked 2026-12-12
  against core.telegram.org/bots/api#botfullinfo), a group's setup
  message and the console say so: unless the bot is an admin there, it gets
  only commands and replies to its messages. Both advise making the bot an
  admin, which needs no re-add: a privacy-mode change reaches only groups
  the bot is added to afterwards (checked 2026-11-29 against
  core.telegram.org/bots/features#privacy-mode), and re-adding the bot
  forgets the group.
- Registered owners can approve or revoke rooms from any chat they are in:
  `/allow CHAT_ID` adds the
  chat to `[telegram.chats]` with its default access, persists config, and
  takes effect immediately; `/deny CHAT_ID` removes the chat's entry, and with
  it the private marking and model pin,
  cancels and drops that room's queued/in-flight work, clears its room state,
  persists config/rooms, and takes effect before any stale result can be sent
  or committed. Live revocation and worker cancellation happen before waiting
  for config persistence. If that config write fails, config and access are
  restored, but already-aborted work stays dropped; after config commits, a
  room-cleanup write failure never re-allows or recreates the denied room.
- Model-room mappings count as allowed chats. They no longer suppress
  pairing (pairing is per-room now); the startup notice states how many
  chats are allowed and that new rooms pair on first contact.
- `/shutdown` requires a registered owner sender; messages older than
  60 seconds are rejected as stale so old updates cannot shut down a fresh
  process.
- Runtime stderr diagnostics use an RFC 3339 local timestamp with milliseconds
  and UTC offset, followed by a level and component. Received-message
  breadcrumbs are `DEBUG` records containing chat id, message id, sender user
  id (`none` when Telegram names no sender), update kind, and route
  (`command` / `model` / `ignored`) only; never message content. The message
  id tells a second message from one delivered twice, and the sender tells
  the owner's messages from another group member's. While privacy mode is
  on, negative allowed or pinned chat ids produce one aggregated
  privacy-mode warning plus a debug id list at startup, because privacy mode
  filters group text before tellm receives it. Repeated identical `getUpdates`
  failures are reported on the first failure and at most every 30 seconds;
  changed failures are reported immediately, followed by an `INFO` recovery
  record. Interactive prompts and explicit subcommand output are not log
  records and remain unprefixed.

## Shared groups

A group is a private room only when an owner says so; every other group is
shared, since tellm can't tell who else reads it. Privacy mode stays off:
with it on, a group where the bot isn't an admin sends it only commands and
replies to its messages, not @mentions (checked 2026-11-28 against
core.telegram.org/bots/features#privacy-mode). So tellm does the filtering
itself.

- Marking: each approved chat's `[telegram.chats]` entry says `"private"`
  or `"shared"`; a group starts shared when it is approved. `/group` shows whether the chat is shared or private (anyone);
  `/group private` and `/group shared` are owner-gated like `/allow` and
  persist the config. Direct chats (positive chat ids) are always private.
  When a group is approved, after the model picker it is asked "Who will use
  this group?" with two buttons, "Just me" (`/group private`) and "Others
  too" (`/group shared`); until an owner chooses, it is shared. `/group` in
  a group shows the same buttons, the current choice checked. The room's
  conversation is kept when the marking changes: a shared group neither
  reads nor writes it. A private full-chat or plan-limit pause stays with
  that conversation. While shared, the group answers addressed messages
  independently, never queues them behind the private message, and suspends
  plan retries. Returning to private resumes the pause. A model change
  while shared drops the private queue with the old conversation.
- Addressed messages only: a message goes to the model only when its text or
  any caption mentions the bot (`@username` as a whole word, ignoring ASCII
  case, as Telegram compares usernames; checked 2026-11-28 against
  core.telegram.org/bots/api#user) or it replies to one of the bot's
  messages (`reply_to_message.from` is the bot's getMe id). A reply to a
  message of another chat or topic doesn't count: Telegram gives it the first
  message of its own thread as `reply_to_message`, which may be the bot's. For
  the same reason it never answers one of tellm's prompts. The text is
  matched rather than Telegram's mention entities, so the check survives
  joined album captions and split texts. Everything else is logged as
  `route=ignored` and costs nothing.
- Each turn stands alone: the room's model, role and settings, without
  history, memory or a carried summary, and the exchange is not stored. The
  mentions of the bot are removed from the text. A reply carries the message
  it replies to, photo or file included, as in every chat (§ Runtime
  model). Only the turn's cost joins the room's total, and no summary runs.
  The answer quotes the message it answers (`reply_parameters`), so the
  group sees whose question it is. The cost line is off unless an owner
  turns it on with `/cost on`, since everyone would read what each answer
  costs; when on, it has no chat size.
- Commands: only `owner_user_ids` use them, except `/help` and `/id`; anyone
  else gets a refusal. An unknown command is ignored rather than refused,
  since it is most likely another bot's. Owners' commands work as anywhere
  else, except that `/mode` shows message mode and refuses changes, `/new
  summary` and `/new answer` are refused (they could post the earlier
  conversation or answer a private message for everyone), and `/memory`,
  `/remember` and `/forget` are refused
  so facts are never listed or echoed where others read them.
- Joins in a private group: Telegram sends bots service messages whatever
  their privacy mode (checked 2026-11-28 against
  core.telegram.org/bots/features#privacy-mode). When `new_chat_members`
  names anyone but the bot and the owners, the group gets a notice that it
  is marked private and that `/group shared` limits the bot to mentions and
  replies. Nothing changes on its own.

## ChatGPT sign-in

OpenAI's Sign in with ChatGPT lets an open-source, locally hosted app use
the signer's ChatGPT plan instead of an API key. It is a preview (checked
2026-12-15 against developers.openai.com/siwc/token-sharing-open-source);
the module comments in `tellm-openai::chatgpt` hold the endpoint details.
tellm signs in, lists the account's models, and runs any `responses` model
configured with `auth = "chatgpt"` on the plan. Using the plan needs a paid
ChatGPT plan: on Free, OpenAI's consent page offers only Upgrade or Cancel,
because tellm is an agent OpenAI hasn't verified.

- Commands, in the terminal only, like `tellm secret set`:
  `tellm chatgpt login`, `tellm chatgpt models`, and `tellm chatgpt logout`,
  which takes `--forget` to drop the account's registration as well.
- Login is OAuth with PKCE (`S256`) and a fresh `state` and `nonce` per
  attempt. tellm listens on `127.0.0.1:1455`, or on any free loopback port
  when that one is taken, at `/auth/callback`; it opens the system browser
  and prints the link in case that fails, and waits up to five minutes.
  Other paths on the listener get a 404 and the wait goes on. The first
  sign-in registers a client with `dynamic_agent_client`,
  `agent_name_hint=tellm` and this host's `ext_agent_host_id`, a random
  `urn:uuid:` saved before the first attempt. The callback's issued client
  id is saved at once, as a pending registration, and is used for the code
  exchange, refreshes and revocation; every later sign-in reuses it, omits
  the name hint, sends the saved email as `login_hint`, and rejects a
  callback that names another client id. When the token endpoint refuses a
  code with `invalid_grant`, tellm runs one more authorization with the
  saved client id, as the docs and OpenAI's reference client
  (github.com/openai/sign-in-with-chatgpt-devkit) do, so no second app is
  registered; a second refusal ends the login. Errors show OpenAI's
  `error_description` and `error_reason`.
  tellm keeps no ID token, so it never sends `id_token_hint`. A sign-in
  after one that did not grant plan use adds `prompt=consent`.
- The ID token is checked before anything is stored: its RS256 signature
  against OpenAI's published keys, using the aws-lc-rs library reqwest's
  TLS already builds, then issuer, audience (the issued client id), expiry
  with a minute of clock leeway, and nonce. A returning sign-in must have
  the registered account's `sub` once one is known; another account is
  refused, and
  `logout --forget` frees the host for it. Plan use counts as allowed only
  when the granted scopes include `chatgpt.tokens.use.direct`; without it
  the sign-in is kept, and `models` says plan use was not allowed. The
  final save takes the refresh lock, so a refresh in another process can't
  write an older session over it.
- The login record is one secret, `chatgpt_login`, in the secret facade
  (§ Configuration): JSON with the host id, the issued client id, the
  validated `sub` and email (absent while the registration is pending), whether plan use was granted, and the session
  (access token, refresh token, scopes, expiry). It is written whole, so
  the rotating refresh token never gets out of step with the rest. A record
  that does not parse is replaced by the next login.
- Refresh: an access token within five minutes of expiry is refreshed before
  use, unless the token response's `earliest_refresh_at` (Unix seconds) has
  not passed and the token is still valid. Each refresh replaces the refresh
  token, and a second use of the old one fails, so refreshes are serialized
  across processes by a lock file, `chatgpt-refresh.lock` beside the
  config, created exclusively and removed when done. A lock older than two
  minutes is taken over; a waiter gives up after a minute. After taking the
  lock, tellm reads the record again in case another process refreshed or
  changed the sign-in, and rechecks plan permission on the record actually
  used. A refresh response that omits `refresh_token` keeps the current
  one; one that omits `scope` carries over the prior granted scopes and
  plan permission, while an explicit `scope` field (including empty)
  replaces them and recomputes `plan_granted` from
  `chatgpt.tokens.use.direct`, persisting the rotated session and refusing
  plan use if that scope is no longer present (checked 2026-12-21 against
  developers.openai.com/siwc/token-sharing-open-source/sign-in and
  token-reference). A refresh error that marks the refresh token dead
  (`invalid_grant`, `invalid_refresh_token`, `token_expired`,
  `refresh_token_expired`, `refresh_token_invalidated`,
  `refresh_token_reused`) clears the session and asks for a new login; any
  other failure keeps the credentials.
- `models` lists the entries of `GET /v1/models` whose `visibility` is
  `list`, in the server's order. It spells out the plan errors the docs give
  a recovery for: not eligible, usage limit reached (with the link to
  ChatGPT's usage settings), and an invalid user.
- Sign-out takes the refresh lock, revokes the refresh token (an empty 200
  means revoked), retrying a transport error or 5xx twice with backoff, then
  clears the session. It keeps the registration and host id, as the docs
  ask, unless `--forget` is given; the host id is kept either way. When
  revocation is not confirmed, tellm says so and points to disconnecting the
  app in ChatGPT's settings.
- Nothing from the flow is logged except a failed revocation's error, which
  carries no token. The printed sign-in link holds the saved email at most.

### Chat on the plan

- A model with `auth = "chatgpt"` (wire format `responses`, and no
  `api_key_secret`, `base_url`, `researcher`, `summary_tokens` or `request`;
  config validation refuses them) sends each request with the sign-in's
  access token as its bearer to `https://api.openai.com/v1/responses`. The token is read from
  the login record once per request (reusing the initial validated record
  when the token is fresh) and refreshed as above when near expiry, under
  the same lock as the terminal commands, rereading under the lock and
  rechecking plan permission on the record actually used, with keychain
  access off the async workers. Nothing is cached in the bot, so a new
  `tellm chatgpt login` applies from the next message without a restart.
  The startup secret check lists `chatgpt_login` when such a model is
  configured.
- The route takes `store: false` and `stream: true` and refuses several
  request fields (checked 2026-12-15, preview limitations). tellm's
  Responses body sends none of them, and its `developer` system message is
  allowed, so a plan request is an ordinary Responses request with
  `stream: true`. This is the one streamed call in tellm (§ Runtime model): the
  client reads the server-sent events to the end and returns the finished
  response, so the room still gets one complete reply. `response.completed`
  or `response.incomplete` finishes it, taking the items from
  `response.output_item.done` events when the finished response lists no
  output; `response.failed` and `error` events end it with their error, and
  a stream that closes before any of them is an error that suggests sending
  the message again.
- The plan route rules out `background` (checked 2026-12-16, preview
  limitations), so tellm keeps the stream open for long replies. It waits
  up to 10 minutes for the response headers. Every chunk, including a
  keep-alive, starts a fresh 10-minute wait. The whole request has a
  one-hour deadline so a stream of keep-alives cannot hold the room
  indefinitely. Responses requests with an API key keep a 10-minute
  deadline for the whole request. Both routes share the connection pool
  and the 10-second connect timeout.
- The plan runs web search but not image generation, and function tools
  would need a namespace, so a plan model gets no research function and
  can't name a researcher. `/imagegen` is off for it, and the client refuses
  both before sending anything.
- `subscription_sharing_usage_limit_exceeded`, at admission or mid-stream,
  becomes `ProviderError::UsageLimit`. OpenAI gives no reset time with it
  and asks apps not to guess one, so a conversation turn that hits it
  pauses the chat instead of guessing (below); a shared group's standalone
  turn just replies with the time it happened (local `HH:MM`) and ChatGPT's
  usage page. Other plan codes keep their code and `param` in the
  message, and the chat adds the documented advice: not eligible means
  another model, an invalid user means signing in again, and an
  unavailable usage check or cut-off stream means trying again shortly.
- Usage comes from the terminal response, through the same parser as for
  API keys. The optional `price` table enables a comparison only (§ Usage
  and cost). No API key, pricing lookup or extra request is involved.
  `/model add` says a plan model needs no key and points to `tellm chatgpt login`.

### Usage-limit pause

The chat's worker (§ Runtime model) pauses a conversation whose turn
stopped at the plan's usage limit; `pause` holds the state, in memory
only, so a restart drops a pause and what it held.

- The failed turn is rolled back like any other and returns the limit and
  the conversation it was in directly to the worker. It tells the chat once:
  the local time, ChatGPT's usage page, the retry schedule, and what
  commands do meanwhile.
- The stopped message is sent again every 15 minutes; the worker waits for
  the next try instead of idling out. A repeated limit, transport failure
  or temporary service error keeps the queue and quietly counts as one
  try. After 24 tries (six hours) the chat gives up, says so, and drops
  what it held.
- Messages sent meanwhile wait behind the stopped one, in order, after the
  album and split-text gathering every message gets; the first gets one
  notice with the next try's time. At most 32 wait; more are dropped with
  one notice. Commands, button presses, answers to tellm's prompts and
  messages with nothing for the model run at once.
- Only a delivered model reply earns the recovery notice. A permanent
  provider error or a delivery failure is reported and ends the pause
  without claiming recovery or retrying a committed turn. In either case
  the held messages follow in order. A later message that hits the limit
  again starts a new pause holding the rest. A reset during a retry
  invalidates the reply and drops the queue with the old conversation.
- A command that changes the room's model (`/model`, a pin) ends the pause:
  the new model answers the stopped message, and the held ones are dropped
  with a notice. A command that starts a new conversation (`/new`, `/role`,
  `/mode message`, a terminal `reset`) drops them all. A summary carries the
  conversation on, so everything keeps waiting. Both are read from
  the room after each command and before each try. Before holding or
  handling a new message the worker also checks for a terminal reset, so
  the first message of the new conversation cannot join the old pause.

## Configuration

- **API keys never travel through Telegram chat** (they would transit
  Telegram's servers and persist in history on both ends). Console-side
  entry: `tellm secret set NAME` or `/model add KEY` from a registered owner, which
  asks for the preset's secret in the tellm terminal using the same visible
  prompt style as first-run setup. If `KEY` is an already-configured custom
  model, `/model add KEY` instead prompts for that model's `api_key_secret`.
  The terminal-control reader has one prompt slot: while a prompt is active,
  terminal lines go to that prompt, `reset`/`exit`/`quit` are rejected as API
  keys rather than executed, and the prompt expires after five minutes so it
  cannot block later prompts indefinitely. The room that ran `/model add`
  waits on its prompt: messages sent there meanwhile are kept and answered
  in order once the prompt ends, and the first of them gets a single notice
  saying so, since the burst of replies would otherwise look like duplicates.
  Both paths store through the
  secret facade (with runtime catalog and `/model add` secret reads and
  writes run off the async workers via `spawn_blocking`, without holding
  shared runtime locks) and are picked up per request without restart. On startup,
  tellm reads each unique configured provider `api_key_secret` once so OS
  keychain permission prompts happen before the first model call in that
  process; missing provider keys are logged but remain non-fatal until a model
  that requires them is used. The missing-key provider error names the console
  fallback.
- Non-secrets: human-editable TOML at `dirs::config_dir()/tellm/config.toml`.
  tellm reads it once at startup, so hand edits take effect at the next
  start. Each chat tellm answers in has one entry under `[telegram.chats]`,
  keyed by chat id: its access, `"private"` or `"shared"`, written alone, or
  a table `{ access, model }` when the chat is pinned. One entry per chat
  means approving, marking, pinning and forgetting a chat each change one
  place, and a chat can't be approved in one list and pinned in another. A
  config from tellm 0.7 or older (`telegram.allowed_chat_ids`,
  `telegram.private_group_ids`, and each model's `telegram_chat_ids`) is
  converted at startup and written back once it validates; a private marking
  of a chat that was neither approved nor pinned is dropped, since it
  approved nothing. The runtime writes the file only for `/allow`, `/deny`,
  pairing, an owner's group add, `/group private|shared`, the bot's removal
  from a group, a group's move to a new id, and `/model pin|unpin|add`. Each of those re-reads the
  file and applies just its own change to what is on disk, so edits made
  while tellm runs are kept; a file that no longer parses is left alone and
  the command fails. Comments are not kept, because the file is written back
  from its parsed values. Every file tellm writes (config.toml, rooms.toml,
  memory, credentials) is replaced atomically through a temp file and a
  rename beside it; a path that is a symlink is followed to its target, so
  a linked file stays linked.
  **Capability routing is explicit** (`wire_format` field per model) — never
  inferred from the spelling of user-chosen keys (parent-app lesson). The two
  ends of the reasoning scale follow the same rule: the optional per-model
  `max_effort` and `off_effort` name the provider values for
  `thinking = "max"` and `thinking = "off"` instead of tellm inferring them
  from `model_name`.
  Provider credentials are referenced by secret name (`api_key_secret`),
  never stored inline. A model with `auth = "chatgpt"` has no key: it runs
  on the ChatGPT sign-in (§ ChatGPT sign-in). Keyless endpoints, especially local Ollama, omit
  `api_key_secret`; `/model add KEY` must not open a key prompt for those
  configured models, and their compat requests omit `Authorization` entirely.
  Custom URLs are parsed as absolute URLs and reject embedded credentials.
  Credential-bearing URLs always require HTTPS. Keyless compat URLs may use
  HTTP on an explicit loopback host by default; a non-loopback HTTP endpoint
  requires `allow_insecure_http = true` in that model's table, making the
  cleartext LAN trust decision visible and local to that endpoint. The opt-in
  never permits credentials over HTTP or permits another URL scheme. Model
  keys are nonempty, whitespace-free command tokens.
- Local Ollama convenience: for compat models whose `base_url` points at the
  default local HTTP Ollama endpoint (`http://localhost:11434`,
  `http://127.0.0.1:11434`, or `http://[::1]:11434`, with or without `/v1`),
  the runtime checks the TCP port before dispatch. If it is down, tellm starts
  `ollama serve` once with `OLLAMA_HOST=127.0.0.1:11434` and waits briefly
  for readiness. Ollama binds there by default (checked 2026-11-27 against
  docs.ollama.com FAQ), so tellm starts it only for `localhost` and
  `127.0.0.1`; a down `[::1]` endpoint is an error that says so. While a
  child tellm started is still running, tellm never starts another: an
  unreachable endpoint with a live child is an error naming its pid, and a
  child that has exited is reaped and may be started again. Before starting
  the server, tellm checks the compat feature and file restrictions. The
  local chat-completions adapter accepts JPEG, PNG and WebP data URLs
  (checked 2026-12-26 against docs.ollama.com/openai and Ollama's
  `decodeImageURL`). For a new image input, tellm calls `POST /api/show`
  before loading model weights and requires the model's reported
  `capabilities` to contain `vision`; a missing capability, malformed metadata,
  or metadata API failure rejects the turn before inference (checked 2026-12-26
  against docs.ollama.com/api-reference/show-model-details). This dynamic check
  applies only to the recognized local Ollama endpoint; other compat endpoints
  retain their provider-defined image behavior.
  Ollama never says that a chat is over the window: it leaves out the oldest
  messages, and a part of a message that is too large on its own, and answers
  the rest. A chat-completions request can't set the window, and Ollama picks
  one by the free memory when it loads the model. So before each request tellm
  loads the model the documented way (`POST /api/generate` with only its
  name), which changes nothing when it is loaded already, and reads
  `context_length` from `GET /api/ps`. A failed connection or timeout in
  either step, or unreadable JSON in a successful lookup, fails the turn.
  An HTTP error reply is left to the chat request, which reports it. A
  message isn't sent when the conversation's measured size plus the message
  (three bytes to a token, 768 tokens to a picture, which is Ollama's own
  count) leaves less room for the answer than a summary gets for its notes (§
  Summaries), or when it is too large on its own (§ Full chats). Models that
  Ollama runs with MLX (`details.format` `safetensors`) are never cut, so they
  have no window to compare with. Neither have cloud models, known by their
  tag (`cloud` or `…-cloud`): loading one would be a paid request (all checked
  2026-12-22 against docs.ollama.com and the source of Ollama 0.40.25).
  A tellm-started Ollama child is
  stopped during tellm shutdown, including terminal `exit`/`quit`, Telegram
  `/shutdown`, SIGINT, SIGTERM, and ordinary panic unwinds, after tellm asks
  Ollama to unload every local model whose request began in the current tellm
  process via `keep_alive: 0` (checked 2026-07-05 against
  docs.ollama.com/api/generate). The child shutdown path sends SIGTERM, waits
  briefly, then falls back to SIGKILL. A 404 / not-found unload response means
  the model is already gone and is removed from tellm's in-memory tracking.
  SIGKILL and power loss cannot run cleanup. An Ollama server that was already
  running, including a possible orphan from an earlier hard kill, is left alone
  rather than adopted and killed. Other compat endpoints, including `https://`
  proxies, LAN binds, remote hosts, and local proxies on different ports, are
  never auto-started or unloaded. Owners can also send `/ollama unload` to
  unload local Ollama models invoked by the current tellm process without
  stopping tellm or `ollama serve`.
- `config.toml`, `rooms.toml`, `credentials.toml`, and `memory.md` use collision-safe unique
  same-directory temp files, file sync, and rename, so a crash or concurrent
  writer cannot expose a partial file. Unix parent-directory sync is attempted
  after commit; failure is a durability warning, not a false failed-commit
  signal. The root binary's `persistence` module owns one ordered thread for
  runtime config/room writes, so an aborted worker cannot detach an older write
  that lands after `/deny`. It also serializes room setting snapshots: failed
  ordinary mutations roll settings back without resurrecting invalidated
  history, while failed denied-room cleanup never restores the in-memory room.
  The files remain separate transactions: a reported I/O failure between
  config and room persistence can leave stale room settings on disk, but never
  restores access or conversation history.
- **Semantic validation at startup** (`Config::validate()`): default model
  exists; model keys are command-safe; model names and secret names are
  nonempty and secret names cannot use tellm's internal marker prefix;
  `max_effort` and `off_effort`, when present, are each one whitespace-free
  token; `max_output_tokens`, when present, is positive and belongs to an
  Anthropic model; `summary_tokens`, when present, is positive and is not
  set on a ChatGPT plan (`auth = "chatgpt"`) model; `context_window`, when
  present, is positive; `[models.KEY.request]`,
  when non-empty, is not set on a ChatGPT plan model, contains only
  JSON-compatible values (no non-finite floats or TOML datetimes), and sets
  no tellm-reserved top-level or nested keys for its wire format; `price` rates and multipliers must be finite and
  non-negative, the long-context input threshold must be positive,
  and unknown `price` fields are a parse
  error rather than silently ignored;
  non-compat models name a secret; compat models have a valid absolute URL;
  credential-bearing endpoints use HTTPS; non-loopback keyless compat HTTP has
  the explicit per-model opt-in described above; URLs contain no embedded
  credentials; each chat is pinned to at most one model; and a `researcher`
  belongs to a Responses or Anthropic model and names another configured
  model that can
  search the web (not chat-completions) and has no researcher of its own.
  All problems are reported at once; the bot refuses invalid config.
- Secrets (bot token, API keys, the ChatGPT login record): OS keychain via `keyring-core` plus direct
  platform-store registration (Apple native keychain, Windows native, zbus
  Secret Service; checked 2026-07-05 after keyring 4.1.3's `v1` wrapper failed
  to register a default store), fallback `0600` file for headless hosts,
  env-var override (`TELLM_<SECRET_NAME>`). Secret writes report the actual
  destination. A successful keychain write removes the stale file entry. A new
  file fallback records an internal preference marker atomically with the value,
  so a recovered stale keychain cannot shadow it; legacy unmarked files remain
  keychain-first. Because the file can outrank the keychain, a
  credentials.toml that exists but cannot be read or parsed makes every
  stored secret count as missing (logged as an error) rather than letting a
  possibly stale keychain value through. A parse error names only the byte
  position, never the line, which may hold a key. An active environment override must be unset before rotation,
  since it remains the effective value. Credentials-file read/modify/write is
  serialized within one process; multiple tellm processes must not share and
  mutate the same config directory concurrently.
  No encrypted-file theater.
- First run: when `config.toml` is absent, the interactive wizard asks for a
  Telegram bot token, validates it with `getMe`, asks for one provider choice
  from the built-in list, which is each lab's most capable model that an
  ordinary API key can call (rechecked 2026-12-12: Claude Fable 5.2, GPT-6.3
  Astra, Grok 4.7, Muse Wonder 1.0 in preview, Gemini 4 Carbon), each with the
  list prices that could be checked against the provider's pricing page
  (Claude Fable 5.2 checked 2026-11-18, GPT-6.3 Astra checked 2026-12-12 and
  rechecked 2026-12-21 including its `> 272,000` input-token long-context
  multipliers `2.0x` input / `1.5x` output, Muse Wonder 1.0 and Gemini 4
  Carbon 2026-11-27; Grok needs none because xAI reports its billed cost). Gemini 4 Carbon gets the price Google charges from 2026-12-01,
  twice its launch price, and no search price, because Google's first 5,000
  searches a month (at most 1,500 a day) are free and a missing search price
  counts searches as free (rechecked 2026-12-12). A secret whose `TELLM_*`
  variable is set is taken from it without a prompt and is not stored, since
  that variable overrides any stored value;
  a set but empty or non-UTF-8 variable stops the wizard with its name. The
  wizard validates the config it is about to write before it stores
  anything, then stores the other Telegram/provider
  secrets via the secret facade, writes nonsecret config last, and explains the
  `/pair CODE` claim step. EOF before completion exits once with an error rather
  than repeatedly prompting on a closed input stream.
  Target: install-to-chatting under two minutes, zero file editing.

## Porting method

**Golden tests, not transcription.** The pure functions (`chunk_text`,
`markdown_to_html`, fallback-trigger classification) get test vectors
generated from the Python reference implementation
(`../consoleChatGPT/console_gpt/telegram_bot.py`) before the Rust versions
are written. Network fallback chains get a small mocked-Telegram harness.

## Distribution

- `cargo-dist` → GitHub Releases with standalone archives (macOS arm64/x86_64,
  Linux GNU x86_64/arm64, Windows x86_64) plus SHA-256 checksums. rustls keeps
  provider transport free of OpenSSL linkage; the GNU Linux builds retain their
  normal glibc runtime dependency and are not described as fully static.
- TLS is reqwest's rustls stack: the aws-lc-rs crypto provider, and server
  certificates checked against the operating system's trust store (Keychain
  on macOS, the Windows certificate store, the system CA bundle on Linux)
  rather than a root list built into the binary. A certificate the system
  trusts, such as a company proxy's, therefore works, and a Linux host needs
  its CA certificates package installed.
- The macOS binaries carry no Developer ID signature and are not notarized:
  the Apple Silicon one has only the linker's ad-hoc signature and the Intel
  one is unsigned. macOS therefore blocks a browser-downloaded copy until the
  user clears its quarantine mark or allows it in System Settings, and the
  keychain asks once per stored secret after each upgrade, because a binary
  without a Team ID is identified by its cdhash. Signing and notarizing
  would need a paid Apple Developer Program membership and the certificate
  in the release workflow's secrets. Local builds can avoid the keychain
  prompts with a free Apple Development certificate (README § Build from
  source).
- Brew tap once there's traction. A sample Dockerfile may exist but is never
  the headline (binary-first, not anti-Docker).

## Non-goals (v1)

- No MCP, no tools beyond provider-native web search / image generation and
  tellm's one research function, whose only effect is a native web search by
  another configured model (§ Research). Private Council is a user
  command and never offered to a model as a tool.
- No streaming, except the ChatGPT plan route, which requires it and is
  read to the end inside its client. No conversation persistence (the curated memory in § Memory
  holds facts, not conversations, and a carried summary lives in memory
  only, like the conversation). No multi-messenger.
- No OpenAI Assistants, no AI-managed model routing: a research model's
  findings are a function result, and it never answers the chat.
- No PDF text extraction (native provider passthrough instead).

## Open questions

1. Anthropic web_fetch: include with web search toggle or leave out.
2. Rich-message availability detection: probe once at startup vs per-send
   fallback (parent does per-send; tellm currently implements per-send).
