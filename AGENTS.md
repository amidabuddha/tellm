# Repository Instructions

These rules apply to every contributor — human, Claude, Codex, or otherwise.

## Source of truth

- **DESIGN.md is authoritative.** Any change that alters architecture,
  scope, security behavior, or a provider mapping MUST update DESIGN.md in
  the same commit. If code and DESIGN.md disagree, that is a bug in the
  commit that introduced the disagreement.
- The Python reference implementation lives in
  `../consoleChatGPT/console_gpt/telegram_bot.py`. Behavior ports are
  specified by golden test vectors generated from it, not by reading intent
  into the prose.

## Work packaging

- Don't open GitHub issues for planned work; the commit messages carry the
  background. Keep commits scoped to one behavioral change with an imperative
  subject line and a body that explains why.
- Golden tests precede ports: `chunk_text` and `markdown_to_html` must be
  implemented against `crates/tellm-telegram/tests/golden/*.json` (remove the
  `#[ignore]` attributes; do not edit the vectors to make tests pass —
  regenerate them from the Python reference if you believe they are wrong,
  and say so in the commit body).

## Documentation

- Docs describe the current state only. Do not add dated implementation logs, acceptance or validation evidence, release reports or completed-task lists; put evidence in commit messages.

## Git workflow

- For routine commit-and-push requests, use `git` directly for staging,
  committing, and pushing. Do not invoke `gh` or a GitHub publishing workflow
  unless a GitHub-specific operation is actually required.
- Do not create pull requests for this repository unless the maintainer
  explicitly requests one. A request to commit and push means exactly those
  operations and stops after the push succeeds.
- Commit locally as work progresses. Push only when the maintainer asks;
  when a milestone is done, ask once whether to push now or not yet.
- A workspace version bump marks the end of an iteration. Bump the version
  only when the maintainer requests a bump or a release. Push a version
  tag only for an explicitly requested release, since it triggers
  `.github/workflows/release.yml` and publishes on GitHub.

## Finishing an iteration

During an iteration, run the verification gate before every commit. Leave
the installed binary in place and skip the local release build until the
workspace version changes. This also applies to ordinary pushes.

When the iteration ends, follow these steps in order.

1. Update the workspace version in `Cargo.toml` and `Cargo.lock`, run the
   verification gate below, and commit the bump locally.
2. Build the release binary, sign it on macOS, and replace the installed
   one atomically:

   ```sh
   cargo build --release
   codesign --force --sign "Apple Development" --identifier tellm target/release/tellm  # macOS only
   install -m 755 target/release/tellm ~/.local/bin/.tellm.new
   mv -f ~/.local/bin/.tellm.new ~/.local/bin/tellm
   ```

   For a private installation with `council.toml` in tellm's config
   directory, use `cargo build --release --features council` in that
   sequence. Keep the default feature set for published binaries.

   `~/.local/bin` must come first on your `PATH`. Never overwrite the
   installed file in place (for example `cp` onto it): macOS caches code
   signatures and can kill the rewritten binary.

   On macOS, sign with your own Apple Development certificate. Any Apple
   Account can create one free in Xcode → Settings → Accounts → (add the
   account) → Manage Certificates → + → Apple Development; it lands in the
   login keychain. It matters because macOS lets a binary read a stored
   secret without asking only when the binary passes two checks on that
   keychain item: its access list, which matches the binary's designated
   requirement (`identifier tellm and anchor apple generic and certificate
   leaf[...]`), and its partition list, which records the signer's Team ID
   (`teamid:…`). A build without a Team ID, whether ad-hoc (what
   `cargo build` produces) or self-signed, is recorded by its cdhash
   instead, which changes with every build, so each new build asks for the
   login password once per stored secret. Signed with your certificate and
   the `tellm` identifier, an "Always Allow" grant carries over to later
   builds. Without a certificate, skip the `codesign` line and expect those
   prompts after each install. If codesign reports no valid identity although
   Xcode lists the certificate, add Apple's WWDR G3 intermediate
   (`https://www.apple.com/certificateauthority/AppleWWDRCAG3.cer`) to the
   login keychain; Xcode does not always install it. The certificate expires
   after a year; after renewing it, the first start asks once more per
   secret.

   On Linux and Windows, skip the `codesign` line: their secret stores do not
   check the binary's signature.
3. Verify: `cmp target/release/tellm ~/.local/bin/tellm` succeeds and
   `command -v tellm` prints `~/.local/bin/tellm`. On macOS with a
   certificate, also check that `codesign -dv ~/.local/bin/tellm` shows a
   `TeamIdentifier` (not `not set`) and `codesign -d -r- ~/.local/bin/tellm`
   shows `identifier tellm and anchor apple generic`.
4. For a requested GitHub release, push the branch and wait for CI to pass
   on the release commit before pushing its version tag. Wait for all
   release builds and publication to succeed, then verify the release,
   downloads and upgrade instructions on GitHub.
5. Remove the build output with `cargo clean`. Keep `Cargo.lock`, source
   and configuration; secrets live in the keychain or the
   user's config directory, never in this repository.

## API surface rule

- **Never write provider API version strings, parameter names, or defaults
  from memory or cached knowledge** — including your own training data and
  any bundled reference. Check the provider's live documentation at
  implementation time and record the check date in a source comment, e.g.
  `// checked 2026-07-04 against platform.claude.com`.
- Known pins as of 2026-07-04: Anthropic web search is
  `web_search_20260318` and MUST set `allowed_callers: ["direct"]` (from
  `_20260209` onward the default routes search through server-side code
  execution, which tellm does not want). Anthropic `budget_tokens` is
  rejected on current models — adaptive thinking + `output_config.effort`
  only.

## Verification (required before every commit)

```sh
cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace
```

(`--workspace` matters: from the root, plain `cargo test` runs only the
binary crate and silently skips every library's tests.)

That leaves out the optional Council command, so on macOS also run:

```sh
cargo clippy --features council --all-targets -- -D warnings && cargo test --features council
```

CI (`.github/workflows/ci.yml`) runs the first gate on Linux, macOS, and
Windows and the Council one on macOS for every push and pull request — the
keychain stores are platform-gated, so only CI compiles all three.

## Hard boundaries (do not cross without a DESIGN.md change)

- No streaming, except the ChatGPT plan route, which requires it and is read
  to the end inside its client (DESIGN.md § ChatGPT sign-in). No MCP. No
  agent tooling beyond provider-native web search /
  image generation and the one built-in research function, which only runs
  a native web search on another configured model (DESIGN.md § Research).
  No SDK crates for providers — raw `reqwest` + `serde`.
- Secrets never enter `config.toml` or logs. No encrypted-file secret
  storage (keychain or 0600 plain file only).
- The unified core stays minimal; provider-specific state rides in opaque
  `turn_items` (see DESIGN.md § Opaque provider state), never as new core
  variants per provider feature.
