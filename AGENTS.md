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
  committing, and pushing. Reserve `gh` for GitHub-specific operations
  such as verifying CI. Keep publishing separate from ordinary pushes.
- Do not create pull requests for this repository unless the maintainer
  explicitly requests one. Finish the iteration before an ordinary push.
- Commit locally as work progresses. Push only when the maintainer asks.
  At a completed milestone, ask once whether to push if the maintainer
  has not already decided.
- Push a version tag only for an explicitly requested release. A tag
  triggers `.github/workflows/release.yml` and publishes on GitHub.

## CI after every push

Follow the CI run for the exact commit pushed to `main` until the Linux,
macOS, Windows and minimum supported Rust version jobs all pass. Check
each job's final result. A cancelled job still needs attention, even if a
later commit passes.

Inspect the annotations and logs of any failed or cancelled job. Rerun
the affected job for transient runner problems and verify the new result.
For a code failure, fix the cause, run the local checks and verify CI on
the corrected commit after the authorized push. If blocked, report the
specific blocker and link the run. Never report a push as fully verified
while a required check is missing, pending, cancelled or failing.

## Versioning

Every completed change to what tellm builds or does gets a new workspace
version automatically. A change to documentation alone keeps the current
version and needs no rebuild or install. Do not wait for a separate bump
request. Group related commits in one iteration and bump once at
completion, before installing or pushing. Use the highest-impact change
in the iteration to choose the increment in `MAJOR.MINOR.PATCH`,
including while the project is at `0.x`.

- **Patch** for backward-compatible fixes and maintenance.
- **Minor** for backward-compatible features or new capabilities.
- **Major** for breaking changes, such as requiring users to migrate
  an existing configuration or change how they invoke a command.

Reset lower components to zero when incrementing a minor or major
version. Rebuilding, installing or pushing an already versioned change
keeps that version.

## Finishing an iteration

Run the verification gate before every commit. During intermediate work,
leave the installed binary in place. When the change is complete, follow
these steps in order.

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
3. Verify that `cmp target/release/tellm ~/.local/bin/tellm` succeeds,
   `command -v tellm` prints `~/.local/bin/tellm` and `tellm --version`
   reports the new workspace version. On macOS with a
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
