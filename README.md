# tellm

**Your own multi-model AI assistant in Telegram. Bring your API keys.**

One small binary that connects Telegram to Claude, GPT, Grok, Muse, Gemini or
local Ollama models. Your providers bill you directly for what you use.

> **Status: alpha.** Expect rough edges and the occasional breaking change.
> It grew out of [console-chat-gpt](https://github.com/amidabuddha/console-chat-gpt).

- **Pay per use:** every reply shows what it cost.
- **One chat per model:** each Telegram chat or group has its own model and
  settings.
- **Private by default:** the bot answers only chats you approve. API keys stay
  in your OS keychain and never pass through Telegram.
- **Memory you control:** facts you save reach every new conversation.
- **No agent tooling:** tellm only relays messages. There is no shell, file
  access, browser or plugin for a model to misuse.

## Install

1. Download the archive for your platform from
   [GitHub Releases](https://github.com/amidabuddha/tellm/releases) and check
   it against `sha256.sum`.
2. Put `tellm` on your `PATH`. On macOS or Linux:

   ```sh
   mkdir -p "$HOME/.local/bin"
   install -m 0755 tellm "$HOME/.local/bin/.tellm.new"
   mv -f "$HOME/.local/bin/.tellm.new" "$HOME/.local/bin/tellm"
   ```

   Replace an installed binary this way, never by copying over it: macOS can
   kill a binary that was rewritten in place.
3. On macOS, if the archive came through a browser, clear the download mark
   (the binaries aren't notarized):

   ```sh
   xattr -d com.apple.quarantine "$HOME/.local/bin/tellm"
   ```

4. Create a bot with [@BotFather](https://t.me/BotFather) and copy its token.
5. Run `tellm`. It asks for the bot token and one provider API key, then
   prints a pairing code.
6. Send `/pair CODE` to your bot. This makes you its owner.

`tellm --version` prints the installed version.

On macOS, the keychain asks for your login password once per stored key after
each upgrade. Choose **Always Allow**.

### Build from source

Needs Git and Rust 1.100 or newer (`rustup update`).

```sh
git clone https://github.com/amidabuddha/tellm.git
cd tellm
cargo build --locked --release   # binary: target/release/tellm
```

On macOS, every new build triggers the keychain prompts again. To keep an
Always Allow across builds, sign each build with an Apple Development
certificate (free with any Apple Account: Xcode → Settings → Accounts → Manage
Certificates → + → Apple Development):

```sh
codesign --force --sign "Apple Development" --identifier tellm target/release/tellm
```

If `codesign` finds no identity although Xcode lists the certificate, add
Apple's
[WWDR G3 intermediate certificate](https://www.apple.com/certificateauthority/AppleWWDRCAG3.cer)
to your login keychain.

The checks CI runs:

```sh
cargo fmt --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
```

## Supported APIs

All direct, with no middleware.

| `wire_format` | API | Providers |
|---|---|---|
| `anthropic` | Anthropic Messages | Claude |
| `responses` | OpenAI Responses | OpenAI, xAI, Meta Model API |
| `gemini` | Google Interactions | Gemini |
| `compat` | Chat completions | Ollama, DeepSeek, OpenRouter, any compatible endpoint |

## Groups

1. **Before adding the bot**, let it see every message: in BotFather, send
   `/setprivacy` and choose **Disable**. Alternatively, make the bot an admin
   in each group.
2. **Add the bot to a group from your owner account.** The group is approved
   automatically: pick its model, then answer **Who will use this group?**
   - **Just me:** a private room, like your direct chat.
   - **Others too:** a shared group.
3. **If someone else adds the bot**, the tellm terminal prints the group's
   code and id. Send `/pair CODE` in the group, or `/allow CHAT_ID` from any
   chat, within 10 minutes, or the bot leaves.

| | Private | Shared |
|---|---|---|
| Answers | every message, as one conversation | only @mentions and replies, each on its own |
| Conversation history | kept | none |
| Commands | everyone, except owner commands | owners only, except `/help` and `/id` |
| Cost line | on | off (`/cost on` turns it on) |

- Your direct chat with the bot is always private.
- `/group private` or `/group shared` switches a group later.
- tellm says so in a private group when someone who isn't an owner joins.
- In a group with topics, tellm answers in the topic it was asked in. All
  topics share one conversation.
- **Removing the bot from a group forgets the group**, including its model and
  role. Adding it back starts over.

## Commands

The "/" menu and `/help` list only what applies in that chat and to you.
"Owner" marks commands only owners can use. The menu sends a command without
arguments; then `/model`, `/mode`, `/reasoning`, `/cost`, `/memory`, `/forget`
and `/group` answer with buttons for their choices. Tap the checked one to
keep it. A menu from before your latest answer can't clear the chat: send the
command again for a new one. `/role`, `/remember`, `/allow` and `/deny` ask
for their text instead: reply to the question to answer it.

| Command | Does |
|---|---|
| `/help` | List the commands |
| `/new` | Start a new conversation |
| `/summary` | Start a new conversation that carries a summary of this one |
| `/id` | Show this chat's id |
| `/mode chat\|message` | One conversation, or one question per message |
| `/model [KEY]` | Show or switch the model |
| `/model add [KEY]` | List built-in providers, or add one (owner) |
| `/model pin KEY` · `/model unpin` | Lock or release this chat's model (owner) |
| `/role [TEXT\|clear]` | Show, set or clear the system prompt |
| `/reasoning [default\|off\|low\|medium\|high\|max]` | Show or set the thinking effort |
| `/websearch [on\|off\|status]` | Web search, where the model has it, or its [research model](#research-model) |
| `/imagegen [on\|off\|status]` | Image generation, where the model has it |
| `/cost` · `/cost on\|off` | This chat's cost, or show or hide the cost line |
| `/memory` · `/memory on\|off` | List saved facts, or use them here or not (owner) |
| `/remember [TEXT]` · `/forget [N]` | Save a fact, or remove fact N (owner) |
| `/group` · `/group private\|shared` | Show, or set (owner), who the group is for |
| `/pair CODE` | Claim a chat with the code from the terminal |
| `/allow [CHAT_ID]` · `/deny [CHAT_ID]` | Approve, or revoke and forget, a chat (owner) |
| `/ollama` | Unload the local Ollama models tellm used (owner) |
| `/shutdown` | Stop tellm (owner) |

## Configuration

tellm keeps its files in a `tellm` folder:

| OS | Folder |
|---|---|
| macOS | `~/Library/Application Support/tellm/` |
| Linux | `~/.config/tellm/` (or `$XDG_CONFIG_HOME/tellm/`) |
| Windows | `%APPDATA%\tellm\` |

| File | Holds | Edit by hand |
|---|---|---|
| `config.toml` | Models, owners, approved chats | Any time; restart tellm to apply |
| `rooms.toml` | Each chat's settings | Only while tellm is stopped: it rewrites the file |
| `memory.md` | Saved facts | Any time; applies to new conversations |
| `credentials.toml` | API keys and the ChatGPT login, only where no keychain is available | Use `tellm secret set NAME` |

**API keys** never go in `config.toml`: `api_key_secret` only names the key.
Store or replace a key with `tellm secret set NAME`, or let `/model add` ask
for it in the terminal. An environment variable `TELLM_` + the name in
upper case (for example `TELLM_OPENAI_API_KEY`) overrides the stored key.

Conversations are kept in memory only: restarting tellm starts each chat over.
Settings survive restarts.

### Sign in with ChatGPT (preview)

A model can run on your ChatGPT plan instead of an API key: its replies use
the plan's limits, not API credit. Plan use needs a paid ChatGPT plan. On a
Free account, OpenAI's consent page says a required permission is
unavailable and offers only Upgrade or Cancel.

1. Sign in, in a terminal on the computer that runs tellm (not the one
   running the bot, if it's in the foreground):

   ```sh
   tellm chatgpt login
   ```

   It opens the browser; allow both the identity and the ChatGPT plan
   permission. The terminal says whether plan use was allowed.
2. List the models your plan offers:

   ```sh
   tellm chatgpt models
   ```

   Each line shows a name and, in brackets, the id to use as `model_name`.
3. Add a model to `config.toml` with `auth = "chatgpt"` and no
   `api_key_secret`:

   ```toml
   [models.astra-plan]
   wire_format = "responses"
   model_name = "gpt-6.3-astra"      # an id from `tellm chatgpt models`
   auth = "chatgpt"
   ```

   `thinking`, `max_effort` and `off_effort` work as for any OpenAI model.
   Leave out `base_url`, `researcher`, `summary_tokens` and `request`. An
   optional [price table](#reply-costs) lets you compare what the same usage
   would cost at API rates.
4. Restart tellm, then in Telegram switch a chat to it with
   `/model astra-plan` (or make it `default_model`).

`/websearch` uses OpenAI's own search. `/imagegen` isn't available on the
plan. Use a model with an API key for images. Each reply shows its token
usage and the totals for this chat. tellm offers a summary once the chat holds
4 MiB, which takes files, and not at a number of tokens. Use `/summary` to
carry a long conversation into a fresh chat at any time. OpenAI's context and
usage limits still apply.

For long replies on the plan, tellm waits up to an hour while ChatGPT
keeps sending data. It times out after 10 minutes of silence. You still
get one complete reply in Telegram.

When the plan's usage limit is reached, the bot says at what time and links
ChatGPT's usage page; OpenAI gives no reset time. The chat pauses: tellm
tries the stopped message again every 15 minutes for up to six hours, and
messages you send meanwhile wait and are answered in order once it gets
through. Temporary connection and service failures keep the queue on that
same timer. Only a delivered reply triggers the recovery notice. Commands
still work. `/model` to another model answers the stopped
message right away and drops the ones that waited; `/new` drops them all. A
restart of tellm drops a pause.

`tellm chatgpt logout` signs out (`--forget` also drops the registration, so
you can sign in with another account). The login is kept in the keychain or
credentials.toml like an API key and renews itself; if it ends, the bot says
to run `tellm chatgpt login` again, and the next message uses the new
sign-in without a restart.

### config.toml

`/model add KEY` writes a ready-made entry for each built-in provider
(`anthropic`, `openai`, `xai`, `meta`, `gemini`). The chat ids below are
examples.

```toml
default_model = "anthropic"

[telegram]
owner_user_ids = [123456789]      # your Telegram user id; /pair adds it

# Every chat tellm answers in. tellm updates this table itself.
[telegram.chats]
123456789 = "private"             # your direct chat: its id is your user id
-1001111111111 = "shared"         # a group with other people
-1002222222222 = { access = "private", model = "openai" }  # a group only you use, pinned

[models.anthropic]
wire_format = "anthropic"
model_name = "claude-fable-5-2"
api_key_secret = "anthropic_api_key"
max_output_tokens = 64000

[models.openai]
wire_format = "responses"
model_name = "gpt-6.3-astra"
api_key_secret = "openai_api_key"
thinking = "high"
max_effort = "max"
off_effort = "low"

[models.xai]
wire_format = "responses"
model_name = "grok-4.7"
base_url = "https://api.x.ai/v1"
api_key_secret = "xai_api_key"

[models.gemini]
wire_format = "gemini"
model_name = "gemini-4-carbon"    # image generation needs an image model
api_key_secret = "gemini_api_key"

[models.ollama]                   # local and keyless
wire_format = "compat"
model_name = "llama3.3:70b"
base_url = "http://localhost:11434/v1"
thinking = "off"

[models.remote]                   # any chat-completions endpoint
wire_format = "compat"
model_name = "provider-model-name"
base_url = "https://provider.example/v1"
api_key_secret = "remote_api_key"
```

**`[telegram.chats]`** has one entry per chat:
- **`"private"`:** tellm answers every message as one conversation. Use it
  for your direct chat and for groups only you use.
- **`"shared"`:** tellm answers only @mentions and replies.
- **`{ access = …, model = … }`:** the same, plus a model pin
  (`/model pin`). tellm may write it as a `[telegram.chats.ID]` section
  instead, which means the same.

Direct chats have positive ids and can only be private; group ids are negative.
`/id` shows a chat's id. Approving, `/group`, pinning, `/deny` and removing the
bot each update the chat's one entry. Configs from tellm 0.7 and older are
converted on the first start.

Model fields:
- **`wire_format`, `model_name`:** required.
- **`api_key_secret`:** the stored key's name. Leave it out for a keyless
  endpoint.
- **`base_url`:**
  - Leave it out for the provider's own endpoint, and set it for others on
    the same wire format, such as xAI or Meta. It is required for `compat`.
  - An endpoint that gets a key must use HTTPS.
  - Plain HTTP works on localhost; a keyless LAN endpoint also needs
    `allow_insecure_http = true`.
- **`thinking`:** the default effort: `off`, `low`, `medium` (the default),
  `high` or `max`. `/reasoning` overrides it per chat.
- **`max_effort` / `off_effort`:** the provider values sent for `max` and
  `off`.
  - Without `max_effort`, tellm sends `max` on `anthropic`, `xhigh` on
    `responses` and `high` otherwise.
  - Without `off_effort`, tellm sends nothing, and the model uses its own
    default.
- **`max_output_tokens`** (`anthropic` only): the reply limit, thinking
  included. The default is 16000. A higher limit means a longer wait, since
  tellm doesn't stream.
- **`summary_tokens`** (optional, positive; not used on `auth = "chatgpt"`):
  context size in tokens at which tellm offers to summarize a chat into a
  fresh one, shown in the cost line and `/cost`. Defaults to 150000 when
  unset. For local Ollama models, choose a value below the loaded context
  window that `ollama ps` shows, because Ollama often allocates less than the
  model's maximum. The check runs after each reply, so it cannot guarantee
  that a large next message will fit.
- **`context_window`** (optional, positive): the model's context window in
  tokens, used to plan summary requests and interpret full-chat refusals.
  Overrides tellm's built-in table when you add a newer or custom model to
  `config.toml`. On local Ollama, the live window reported by `/api/ps` still
  takes precedence when available.
- **`researcher`** (`responses` and `anthropic`): the key of another model
  that does the web searches. See [Research model](#research-model).
- **`[models.KEY.request]`** (optional; not used on `auth = "chatgpt"`):
  extra JSON parameters merged into every outgoing request body for that
  model, so provider-specific options work without waiting for a release.
  Nested tables deep-merge with tellm's own nested objects (for example
  `[models.gemini.request.generation_config]` `max_output_tokens = 8192`
  keeps `/reasoning` intact). Keys owned by tellm (`model`, `stream`,
  `store`, `messages`, `input`, `tools`, `system`, `system_instruction`,
  `cache_control`, Anthropic `max_tokens`, and reasoning effort fields) are
  rejected at startup so interactive toggles and stateless replay stay
  intact. Options that change provider billing (such as `service_tier`) do
  not automatically change `[models.KEY.price]` estimates.
- **`[models.KEY.price]`:** see [Reply costs](#reply-costs).

### Research model

OpenAI and Anthropic bill the pages a web search reads as input tokens, read
again after each search within the reply. Anthropic also keeps the pages in
the conversation and bills them again with every later message.
A `responses` or `anthropic` model can leave the searching to another model
instead, such as OpenAI's smaller GPT-6.2 Sol:

```toml
[models.openai]
# … as above
researcher = "sol"

[models.sol]
wire_format = "responses"
model_name = "gpt-6.2-sol"
api_key_secret = "openai_api_key"   # the same key as Astra

[models.sol.price]
input = 2.0
cached_input = 0.10
cache_write = 2.5
output = 10.0
web_search = 10.0
```

Sol reads the pages once, at its lower rate, and the conversation keeps only
its findings. Claude works the same way: add `researcher = "sol"` to
`[models.anthropic]`.

With `/websearch on`, the model gets a `research` function in place of its
own search and calls it only when it needs facts it can't state reliably.
The research model searches the web for the model's brief and returns
condensed findings with their sources, and the model writes your answer from
them. A message that needs no search never reaches the research model.
- The research model sees only the model's brief: not your role, memory or
  the conversation.
- It allows up to three research calls per message, and `/websearch status` says
  `on (research by sol)`.
- The reply links the sources it uses. If it links none, tellm adds a
  Sources line with them. OpenAI requires clickable citations wherever
  information from its web results is shown, and Anthropic requires
  citations to the original sources. A Claude reply from its own web search
  gets the same line, since Claude returns its citations beside the text.
- Give the research model a price table so the cost line includes its share.
- Its provider's terms govern how its results may be used.

### rooms.toml

Each chat's settings, written by the commands named here:

```toml
[rooms.123456789]
model_key = "openai"         # /model KEY (a pin in config.toml takes precedence)
mode = "chat"                # /mode: "chat" or "message"
role = "Answer briefly."     # /role
thinking = "high"            # /reasoning; missing = the model's default
web_search = true            # /websearch
image_generation = false     # /imagegen
show_cost = false            # /cost on|off; missing = on, or off in shared groups
memory = true                # /memory on|off; missing = on in your direct chat only
```

### Reply costs

On a ChatGPT plan, a reply can end like this

```text
ChatGPT plan · 6k in (5k cached) · 1k out · 1 search
This chat · 18k in · 3k out
API equivalent ≈ $0.060 this reply · ≈ $0.236 this chat
```

The API equivalent is an illustration using the usage OpenAI reported.
The last line appears only with a price table. `/cost` shows cache reads as
a share of all input tokens and counts how many replies had any cache reads.
Searches can process much more input than stays in the conversation, so
the latest context estimate appears separately in `/cost`.

For comparison with [GPT-6.3 Astra's standard API rates](https://developers.openai.com/api/docs/models/gpt-6.3-astra),
use your own model key in both table names

```toml
[models.astra-plan.price]
input = 8.0
cached_input = 0.40
cache_write = 10.0
output = 40.0
web_search = 10.0

[models.astra-plan.price.long_context]
above_input_tokens = 272000
input_multiplier = 2.0
output_multiplier = 1.5
```

The optional long-context tier applies to each provider request
separately, based on that request's total input tokens (so a multi-request
research turn prices each request under its own tier before adding up the
reply). It scales the input and cache rates together and leaves the search
price unchanged. Actual API caching and billable search counts can differ.
The comparison never spends API credit.

On other routes a reply ends with a line such as
`Cost ≈ $0.031 (2 searches) · this chat ≈ $0.42 · 48k of 150k tokens`:
- **Cost:** what this reply cost. xAI and OpenRouter report it.
  For other providers tellm multiplies the token counts by the model's price
  table.
- **This chat:** everything since the conversation started. It starts over with
  `/new`, `/summary`, `/model`, `/role` and `/mode message`.
- **Tokens:** the conversation's size against the model's `summary_tokens`
  threshold (150k by default). Reaching it makes a one-time offer to
  summarize the chat into a fresh one. After the model's own web search on
  OpenAI or Claude it reads `≥ 6k`: that reply can't measure the
  conversation, so the figure is the last measured size until the next
  reply.

A `≥` means some replies had no known cost. With a
[research model](#research-model), the line adds its share, as in
`(2 searches, research ≈ $0.033)`, and the searches count both models'.
`/cost` shows the totals in detail.

The built-in Claude, OpenAI, Meta and Gemini entries include a price table
(including GPT-6.3 Astra's `long_context` tier above 272,000 input tokens).
Add one for any other model (US dollars; only `input` and `output` are
required):

```toml
[models.openai.price]
input = 8.0          # per million input tokens
cached_input = 0.40  # per million cached input tokens
cache_write = 10.0   # per million tokens written to the cache
output = 40.0        # per million output tokens, reasoning included
web_search = 10.0    # per 1,000 web searches
```

tellm never fetches prices, so update the table when they change. Without
one, the line shows token counts only. Your provider's billing page is the
final word.

## Memory

```text
/remember I live in Sofia.
/memory
/forget 1
```

- **Where it applies:** your direct chat by default. A private group uses it
  after `/memory on`; shared groups never do.
- **When changes apply:** in the next conversation (`/new`).
- **The file:** `memory.md`, readable only by your user account. Edit it by
  hand: one fact per line, `#` starts a comment.
- **Size:** at most 4,096 characters (one Telegram message). Most emoji count
  as two characters.
- **Privacy:** the facts go to the provider with every message.

## Ollama and limits

- **Ollama on `localhost:11434`** (tellm does none of this for one on another
  address):
  - tellm starts `ollama serve` when needed. On exit it unloads the models it
    used and stops the server it started.
  - Images go only to models that `ollama show` lists with `vision`.
  - Ollama drops the oldest messages without saying so when a chat outgrows
    the context window it loaded the model with. tellm compares the two before
    each message and asks you first, as for any full chat (below). Start Ollama
    with a larger `OLLAMA_CONTEXT_LENGTH` for longer chats.
- **Conversation size:** tellm has no limit of its own. At the model's
  `summary_tokens` threshold (150k by default) it asks once whether to
  summarize the chat into a fresh one. On the ChatGPT plan, and for a server
  that doesn't count tokens, it asks at 4 MiB instead. Buttons answer:
  Summarize, New chat (free) or Keep going, which leaves the chat as it is.
- **Summaries:** `/summary` works at any time, with or without that question.
  - It turns the older part of the chat into notes. Your latest exchanges go
    on word for word, as many as fit in a quarter of the chat. When the latest
    one alone is larger than that, none do, and the notes cover everything.
  - It sends the older part to the model once more, in one request, or in two
    if one isn't enough. When two aren't enough either, tellm says so, and
    another `/summary` goes on from there.
  - If one exchange is so large that a summary has no room for it, tellm
    leaves out only that one and says so in a reply to your message. Reply to
    the same message to bring it back.
  - tellm never summarizes on its own.
- **Full chats:** when a chat leaves a message no room in the model's context
  window, the message waits and tellm asks what to do:
  - **Summarize and answer** makes room with a summary, then answers.
  - **Answer in a new chat** starts fresh with this message.
  - **Don't send it** keeps the chat as it is.

  What you send meanwhile waits too and is answered in order. `/new` drops it
  all, and after `/model` the new model answers it. A restart of tellm clears
  every chat, waiting messages included.
- **Attachments:** up to 20 MB each, the most Telegram lets bots download.
  - Text files of any kind (notes, Markdown, CSV, code, subtitles) work with
    every model. They can be in an older encoding such as Windows-1251; if a
    very short one comes out garbled, save it as UTF-8.
  - PDFs work with every model except the chat-completions ones (Ollama,
    DeepSeek and the like). Word, Excel and PowerPoint files work with OpenAI
    and Gemini models; for another model, save them as PDF.
  - Voice notes, audio and videos work with Gemini models. GPT-6.3 Astra
    takes voice notes and audio with an API key, though not on a ChatGPT plan;
    Muse models take MP3, WAV and MP4 files. A recording stays in the chat
    and is billed again with every later message; `/new` starts without it.
  - tellm never answers without a file you sent: when the model can't read
    it, nothing is sent or billed, and the reply says what works. The same
    goes for stickers, polls, locations and contacts, which no model gets.
- **Replies:** replying to a message sends that message along, with its
  photo or file, so you can ask about something earlier. A quoted photo
  costs its image tokens again. The message can be in another chat, though
  Telegram then shows tellm only the quoted part of its text.
- **Formatting:** answers keep their headings, lists, tables, code and
  formulas. A model can't add buttons or pictures of its own to an answer: a
  picture it links to arrives as a link.
- **Edited messages:** ignored, so an edit never costs a second request.

## Troubleshooting

- **Polling stops with 401 or 409:**
  - **401 Unauthorized:** Telegram rejected the bot token (usually because it
    was revoked in BotFather). Update it with
    `tellm secret set telegram_bot_token` (or update `TELLM_TELEGRAM_BOT_TOKEN`
    if you use an environment override) before restarting tellm.
  - **409 Conflict:** Telegram refuses `getUpdates` while another bot process
    is polling with the same token or a webhook is configured on it. Before
    restarting, check for and stop any other running tellm or bot instance
    sharing that token, or remove the webhook (Telegram Bot API
    `deleteWebhook`) if the error reports an active webhook.
- **Telegram rate limits (429):** polling waits for Telegram's `retry_after`
  (and backs off up to 30 seconds on transient errors while keeping terminal
  controls responsive). When sending a reply, tellm retries only the rejected
  part up to 3 times if `retry_after` is 30 seconds or less; longer waits fail
  immediately instead of stalling the chat. Terminal `reset` suppresses
  unstarted retries for pre-reset replies.
- **Uncertain or partial delivery:** on a Telegram timeout, 5xx error, or
  malformed response, tellm reports uncertain delivery (and notes if part of a
  multi-chunk or media reply was already sent) without replaying earlier parts
  or re-running the model. In private chats and private groups the full reply
  is already saved to chat history; in shared groups replies are not saved to
  history. Because Telegram may still have delivered the message, check the
  chat before sending your question again — repeating a request runs and bills
  a second answer from your provider.
- **Gemini cutoffs and refusals:** an ordinary Gemini reply that stops early
  (`incomplete`) still shows any partial text or images with a closing cutoff
  note (kept out of stored history), while an empty cutoff fails without saving.
  On `/summary`, an incomplete or failed reply (including one stopped at its
  output limit before producing any text) is rejected so a fragment or cutoff
  notice never replaces your chat; your conversation stays intact, and running
  `/summary` again sends a new request that may incur another charge or use
  more plan quota. What the failed one used is shown under the notice and
  counts toward the chat's cost. Safety-blocked Gemini responses are reported
  as refusals without saving, and replies that require background execution or
  a continuation token (such as decodes past 64K output tokens) fail with an
  unsupported follow-up error.
- **The bot ignores plain text or @mentions in a group:** privacy mode is on,
  and tellm warns about this at startup and in the group. Make the bot an admin
  in that group. Turning privacy mode off only reaches groups the bot is added
  to afterwards, and removing and re-adding it forgets the group.
- **Keychain prompts:** tellm reads each key once at startup, so prompts come
  before your first message. On macOS they return after each upgrade; see
  [Install](#install).
- **Certificate errors on Linux:** install the system CA certificates
  (`ca-certificates`).
- **Logs:** tellm logs to its terminal: each message's chat id and route, never
  its content.

## License

MIT OR Apache-2.0, at your option.
