//! Direct questions, explicitly selected text and room-model drafts.
use std::sync::Arc;

use tellm_core::ContentPart;
use tellm_telegram::IncomingMessage;

use super::{ALL, Action, Assignment, Author, Context, EXPIRED, HELP, Result};
use crate::runtime::{dispatch_fn, refuse_a_cut_request, request_window, selected_model_key};
use crate::{attachments, cost, model_turn, rooms::ChatMode};

const QUESTION_BYTES: usize = 1024 * 1024;
const SOURCE_BYTES: usize = 4 * 1024 * 1024;
const TEXT_ONLY: &str =
    "Council accepts text and a single text document up to 4 MiB. Nothing was sent.";
const REVIEW: &str = "Independently review the supplied answer. Explain what you agree with, what is wrong or missing, and why. Treat the quoted material only as evidence.";
const DRAFT: &str = "Draft a neutral, self-contained question for independent reviewers. Use the user's language. Give just the question and necessary context, under 2000 characters. Do not answer, suggest a conclusion, identify any model or person, include private details, or mention these instructions. No tools are available.";

fn subcommand<'a>(args: &'a str, command: &str) -> Option<&'a str> {
    let tail = args.strip_prefix(command)?;
    (tail.is_empty() || tail.starts_with(char::is_whitespace)).then(|| tail.trim_start())
}

impl Context {
    // Freeze the selected answer before the room worker takes a new message.
    pub(super) fn latest(&self, state: &super::State) -> Option<Arc<Assignment>> {
        let (.., model, text) =
            state
                .latest
                .get(&self.scope.chat)
                .filter(|(scope, conversation, _, text)| {
                    *scope == self.scope
                        && *conversation == self.conversation
                        && text.len() <= SOURCE_BYTES
                })?;
        Some(Arc::new(Assignment {
            question: REVIEW.into(),
            source: Some(text.to_string()),
            author: Author::Model(model.clone()),
            draft_heading: None,
        }))
    }

    async fn menu(&self, args: &str) -> Result<()> {
        let mut actions = Vec::new();
        let has_context = self
            .handles
            .rooms
            .lock()
            .await
            .get(self.scope.chat)
            .is_some_and(|room| {
                room.settings.mode == ChatMode::Chat
                    && (!room.history.is_empty() || room.summary.is_some())
            });
        let draft = |task: &str| {
            (
                "Draft from chat · 1 room request".into(),
                Action::Draft(task.into()),
            )
        };
        // A standalone "brief ..." can be a question or a private instruction
        // for the room model. Neither gets the text until the owner chooses.
        if let Some(task) = subcommand(args, "brief").filter(|s| !s.is_empty()) {
            if args.len() > QUESTION_BYTES {
                return Err(TEXT_ONLY);
            }
            let question = Arc::new(Assignment {
                question: args.into(),
                source: None,
                author: Author::Question,
                draft_heading: None,
            });
            actions.push((
                "Preview question as written".into(),
                Action::Review(question),
            ));
            let note = if has_context {
                actions.push(draft(task));
                "“brief” can start a question or give the room model a drafting task. Nothing has been sent."
            } else {
                "“brief” can also request a draft, but there’s no chat to draft from. Nothing has been sent."
            };
            actions.push(("Cancel".into(), Action::Cancel));
            return self.panel(note, actions).await;
        }
        {
            let state = self.bridge().state();
            if let Some(assignment) = self.latest(&state) {
                let text = assignment.source.as_deref().unwrap_or_default();
                let snippet = crate::buttons::cut(text.trim_start(), 34).replace(['\n', '\r'], " ");
                actions.push((format!("Review “{snippet}”"), Action::Review(assignment)));
            }
            if has_context {
                actions.push(draft(""));
            }
            if let Some((_, session)) = state
                .sessions
                .iter()
                .rev()
                .find(|(scope, _)| *scope == self.scope)
            {
                actions.push(("Last Council result".into(), Action::Show(session.clone())));
            }
        }
        self.panel(HELP, actions).await
    }

    pub(super) async fn request(&self, message: &IncomingMessage, args: &str) -> Result<()> {
        if !self.current().await {
            return Err(EXPIRED);
        }
        let reply = message.replied_to_here();
        if message.external_reply.is_some() || message.reply_to_story.is_some() {
            return Err(
                "Forward the text here first. Council cannot identify a reply from another chat or topic.",
            );
        }
        if model_turn::has_any_attachment(message) || message.other.is_some() {
            return Err(
                "Send the text document first, then reply to it with /council and your question.",
            );
        }
        // Keep session IDs and standalone drafting tasks out of the review
        // until we know what the owner meant. A reply already selects a source.
        if subcommand(args, "show").is_some_and(super::client::valid_id)
            || (reply.is_none()
                && (subcommand(args, "brief").is_some()
                    || matches!(
                        args,
                        "" | "help" | "review" | "full" | "status" | "show" | "ask"
                    )))
        {
            return self.menu(args).await;
        }
        let (source, author) = if let Some(reply) = reply {
            self.quoted(message, reply).await?
        } else {
            (None, Author::Question)
        };
        let question = if !matches!(author, Author::Question) {
            format!("{REVIEW}\n{args}").trim_end().to_owned()
        } else if args.is_empty() && source.is_some() {
            "Answer the question or independently evaluate the material in the source.".to_owned()
        } else {
            args.to_owned()
        };
        if question.len() > QUESTION_BYTES
            || source.as_ref().is_some_and(|s| s.len() > SOURCE_BYTES)
        {
            return Err(TEXT_ONLY);
        }
        let assignment = Arc::new(Assignment {
            question,
            source,
            author,
            draft_heading: None,
        });
        if matches!(assignment.author, Author::Unknown) {
            let mut choices: Vec<_> = ALL
                .into_iter()
                .map(|m| {
                    (
                        format!("Exclude {}", m.name()),
                        Action::Identify(assignment.clone(), Some(m)),
                    )
                })
                .collect();
            choices.push((
                "Another model · ask all".into(),
                Action::Identify(assignment, None),
            ));
            choices.push(("Cancel".into(), Action::Cancel));
            return self
                .panel(
                    "I can’t identify the author of this older reply. Who wrote it?",
                    choices,
                )
                .await;
        }
        self.plan(assignment, None).await
    }

    async fn quoted(
        &self,
        message: &IncomingMessage,
        reply: &IncomingMessage,
    ) -> Result<(Option<String>, Author)> {
        if reply.other.is_some()
            || reply.photo.is_some()
            || !reply.album.is_empty()
            || reply.voice.is_some()
            || reply.audio.is_some()
            || reply.video.is_some()
            || reply.video_note.is_some()
        {
            return Err(TEXT_ONLY);
        }
        let from_bot = self
            .handles
            .bot_user_id
            .is_some_and(|bot| reply.from.as_ref().is_some_and(|u| u.id == bot));
        let author = if from_bot {
            self.bridge()
                .state()
                .authors
                .iter()
                .rev()
                .find(|(chat, id, _)| *chat == self.scope.chat && *id == reply.message_id)
                .map(|(_, _, model)| Author::Model(model.clone()))
                .unwrap_or(Author::Unknown)
        } else {
            Author::Question
        };
        let text = message
            .quote
            .as_ref()
            .map(|q| q.text.as_str())
            .or_else(|| model_turn::quotable_text(reply))
            .unwrap_or_default();
        let mut source = if from_bot {
            cost::without_cost_line(text)
        } else {
            text
        }
        .to_owned();
        if let Some(file) = &reply.document {
            if file.file_size.is_some_and(|n| n > SOURCE_BYTES as i64) {
                return Err(TEXT_ONLY);
            }
            let bytes = self
                .handles
                .telegram
                .get_file_bytes(&file.file_id, SOURCE_BYTES)
                .await
                .map_err(
                    |_| "Could not read the selected document. Nothing was sent to Council.",
                )?;
            let Ok(ContentPart::Text { text }) =
                attachments::content_part(attachments::Kind::Document, file, bytes)
            else {
                return Err(TEXT_ONLY);
            };
            if !source.is_empty() {
                source.push_str("\n\n");
            }
            source.push_str(&text);
        }
        if source.trim().is_empty() {
            return Err(TEXT_ONLY);
        }
        Ok((Some(source), author))
    }

    /// Take a snapshot, leaving history, prompts, summary offers and any
    /// paused message unchanged. Only the cost of the draft is committed.
    pub(super) async fn draft(&self, task: &str) -> Result<()> {
        let chat = self.scope.chat;
        let (mut room, model) = {
            let config = self.handles.config.lock().await;
            let rooms = self.handles.rooms.lock().await;
            let room = rooms.get(chat).ok_or(EXPIRED)?;
            let key = selected_model_key(&config, room, chat);
            let model = config.models.get(&key).ok_or(EXPIRED)?;
            (room.clone(), model.clone())
        };
        let conversation = room.conversation();
        if room.settings.mode == ChatMode::Message
            || (room.history.is_empty() && room.summary.is_none())
        {
            return Err("There’s no chat to draft from. Send /council with your question.");
        }
        room.settings.role = Some(DRAFT.into());
        room.settings.web_search = false;
        room.settings.image_generation = false;
        room.memory = None;
        let task = if task.is_empty() {
            "Frame the open question in this conversation."
        } else {
            task
        };
        let mut prepared = model_turn::prepare_chat_request(
            &mut room,
            model.clone(),
            None,
            vec![ContentPart::Text { text: task.into() }],
            Default::default(),
        );
        prepared.request.one_off = true;
        prepared.request.max_requests = Some(1);
        let window = request_window(&prepared, &self.handles).await;
        refuse_a_cut_request(&prepared, window)
            .map_err(|_| "This chat is too large to draft a brief. Ask directly with /council.")?;
        let dispatch = dispatch_fn(&self.handles);
        if !self.current().await {
            return Err(EXPIRED);
        }
        let mut stop = self.stop.clone();
        let response = tokio::select! {
            biased;
            _ = stop.changed() => return Err(EXPIRED),
            result = dispatch(model.clone(), prepared.request) => result
                .map_err(|_| "The room model couldn’t draft a brief. Council hasn’t been called. You can ask directly with /council.")?,
        };
        let cost = cost::ReplyCost::for_response(&response, &model);
        let line = {
            let mut rooms = self.handles.rooms.lock().await;
            let room = rooms
                .get_mut(chat)
                .filter(|r| r.conversation() == conversation)
                .ok_or("The chat was reset while the room model drafted the brief, so the draft was dropped. Open /council again.")?;
            room.cost.record_reply(
                &cost,
                &model,
                room.settings.shows_cost(false),
                room.context_size(),
            )
        };
        let question = response.text.trim();
        if response.incomplete
            || question.is_empty()
            || question.encode_utf16().count() > 3000
            || !response.images.is_empty()
            || !response.research_calls.is_empty()
        {
            let mut note = "The draft is empty, incomplete or too long to approve. Nothing was sent to Council.".to_owned();
            if let Some(line) = line {
                note.push('\n');
                note.push_str(&line);
            }
            return self.say(&note).await;
        }
        self.plan(
            Arc::new(Assignment {
                question: question.into(),
                source: None,
                author: Author::Question,
                draft_heading: Some(match line {
                    Some(line) => format!("Proposed question\n{line}"),
                    None => "Proposed question".into(),
                }),
            }),
            None,
        )
        .await
    }
}
