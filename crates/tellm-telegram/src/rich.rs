//! A reply's Markdown as the typed blocks of a Telegram rich message.
//!
//! `sendRichMessage` also takes Markdown or HTML source, but then Telegram
//! parses what a model wrote or copied from a web page: its Markdown takes
//! any HTML tag, so a `<tg-button>` becomes a working button and `![](URL)`
//! makes Telegram fetch the address (checked 2026-12-22 against
//! core.telegram.org/bots/api#rich-markdown-style). The text of a block is a
//! plain string that nothing parses for markup, so a message holds only what
//! this module builds: text, its formatting, and links.

use std::collections::VecDeque;
use std::ops::Range;

use pulldown_cmark::{Alignment, CodeBlockKind, Event, LinkType, Options, Parser, Tag};
use serde_json::{Value, json};

use crate::chunk_text;

/// Telegram's limits for one rich message (checked 2026-12-22 against
/// core.telegram.org/bots/api#rich-message-limits). Nested blocks, list items
/// and table rows count as blocks; formatting and blocks nest together.
const MAX_BLOCKS: usize = 500;
const MAX_NESTING: usize = 16;
const MAX_TABLE_COLUMNS: usize = 20;

/// GitHub's Markdown, which models write, plus footnotes and `$` formulas.
const SYNTAX: Options = Options::ENABLE_TABLES
    .union(Options::ENABLE_STRIKETHROUGH)
    .union(Options::ENABLE_TASKLISTS)
    .union(Options::ENABLE_FOOTNOTES)
    .union(Options::ENABLE_MATH);

/// One rich message of a text.
#[derive(Debug)]
pub(crate) struct RichPart {
    /// The Markdown the blocks show, for a plainer format if Telegram
    /// refuses them.
    pub(crate) source: String,
    pub(crate) blocks: Vec<Value>,
}

/// `text` as rich messages of at most `chunk_size` characters and
/// [`MAX_BLOCKS`] blocks each, cut at line breaks.
pub(crate) fn rich_parts(text: &str, chunk_size: usize) -> Vec<RichPart> {
    let mut sources = VecDeque::from(chunk_text(text, chunk_size));
    let mut parts = Vec::new();
    while let Some(source) = sources.pop_front() {
        if source.trim().is_empty() {
            continue;
        }
        let (blocks, count) = render(&source);
        let chars = source.chars().count();
        if count > MAX_BLOCKS && chars > 1 {
            for piece in chunk_text(&source, chars.div_ceil(2)).into_iter().rev() {
                sources.push_front(piece);
            }
        } else {
            parts.push(RichPart { source, blocks });
        }
    }
    parts
}

/// The blocks `source` shows, and how many they are as Telegram counts them.
fn render(source: &str) -> (Vec<Value>, usize) {
    let mut renderer = Renderer {
        source,
        frames: vec![Frame::new(Kind::Group)],
        count: 0,
    };
    for (event, range) in Parser::new_ext(source, SYNTAX).into_offset_iter() {
        renderer.handle(event, range);
    }
    renderer.finish()
}

struct Renderer<'a> {
    source: &'a str,
    /// The containers open at this point, the message itself first.
    frames: Vec<Frame>,
    /// The blocks built so far, as Telegram counts them.
    count: usize,
}

/// A container whose end hasn't been reached.
struct Frame {
    kind: Kind,
    /// Its finished blocks; a list's items; a table's rows; a row's cells.
    blocks: Vec<Value>,
    /// Its text that isn't in a block yet.
    texts: Vec<Value>,
}

enum Kind {
    /// Adds nothing of its own: the message, a paragraph, or a block nested
    /// deeper than Telegram takes. Its blocks join those around it.
    Group,
    Quote,
    List {
        next_number: Option<u64>,
    },
    Item {
        number: Option<u64>,
        done: Option<bool>,
    },
    Footnote(String),
    Details(Details),
    Heading(u8),
    Code(String),
    /// A block of raw HTML.
    Html,
    Table(Vec<Alignment>),
    /// A table Telegram can't show, kept as its Markdown.
    TableSource(Range<usize>),
    Row,
    Cell,
    Style(&'static str),
    /// Formatting opened by an HTML tag, which may never be closed.
    HtmlStyle {
        style: &'static str,
        opened_with: String,
    },
    Link(String),
    Image(String),
    /// Formatting nested deeper than Telegram takes.
    Unstyled,
}

/// The start of a `<details>` block.
struct Details {
    /// Its tags as written, which show if it is never closed.
    opened_with: String,
    /// The summary as plain text.
    summary: String,
    open: bool,
}

impl Frame {
    fn new(kind: Kind) -> Self {
        Self {
            kind,
            blocks: Vec::new(),
            texts: Vec::new(),
        }
    }
}

impl Renderer<'_> {
    fn handle(&mut self, event: Event<'_>, range: Range<usize>) {
        let source = self.source;
        match event {
            Event::Start(tag) => self.start(tag, range),
            Event::End(_) => self.end(),
            Event::Text(text) | Event::Html(text) => self.push_text(&text),
            Event::SoftBreak | Event::HardBreak => self.push_text("\n"),
            Event::Code(code) => self.push_leaf(json!({ "type": "code", "text": &*code }), &code),
            Event::InlineHtml(html) => self.inline_html(&html),
            // `$5-$10` is two prices, not a formula.
            Event::InlineMath(_)
                if source
                    .as_bytes()
                    .get(range.end)
                    .is_some_and(u8::is_ascii_digit) =>
            {
                self.push_text(&source[range]);
            }
            Event::InlineMath(formula) => self.push_leaf(math(&formula), &source[range]),
            Event::DisplayMath(formula) => {
                if matches!(self.top().kind, Kind::Group | Kind::Item { .. }) {
                    self.push_block(math(&formula));
                } else {
                    self.push_leaf(math(&formula), &source[range]);
                }
            }
            Event::FootnoteReference(name) => {
                self.push_leaf(json!({ "type": "superscript", "text": &*name }), &name);
            }
            Event::Rule => self.push_block(json!({ "type": "divider" })),
            Event::TaskListMarker(checked) => {
                let item = self
                    .frames
                    .iter_mut()
                    .rev()
                    .find_map(|frame| match &mut frame.kind {
                        Kind::Item { done, .. } => Some(done),
                        _ => None,
                    });
                if let Some(done) = item {
                    *done = Some(checked);
                }
            }
        }
    }

    fn start(&mut self, tag: Tag<'_>, range: Range<usize>) {
        // The levels Telegram still takes, one held back for the paragraph
        // that a list item's text becomes.
        let levels = MAX_NESTING.saturating_sub(self.frames.len());
        let kind = match tag {
            Tag::Paragraph => Kind::Group,
            Tag::Heading { level, .. } => Kind::Heading(level as u8),
            Tag::BlockQuote(_) if levels > 1 => Kind::Quote,
            Tag::List(first) if levels > 2 => Kind::List { next_number: first },
            Tag::Item => match &mut self.top_mut().kind {
                Kind::List { next_number } => {
                    let number = *next_number;
                    *next_number = number.map(|number| number + 1);
                    Kind::Item { number, done: None }
                }
                _ => Kind::Group,
            },
            Tag::CodeBlock(CodeBlockKind::Fenced(info)) => {
                Kind::Code(info.split_whitespace().next().unwrap_or("").to_string())
            }
            Tag::CodeBlock(CodeBlockKind::Indented) => Kind::Code(String::new()),
            Tag::HtmlBlock => Kind::Html,
            Tag::FootnoteDefinition(name) => Kind::Footnote(name.to_string()),
            Tag::Table(columns) if levels > 4 && columns.len() <= MAX_TABLE_COLUMNS => {
                Kind::Table(columns)
            }
            Tag::Table(_) => Kind::TableSource(range),
            Tag::TableHead | Tag::TableRow => Kind::Row,
            Tag::TableCell => Kind::Cell,
            Tag::Emphasis if levels > 0 => Kind::Style("italic"),
            Tag::Strong if levels > 0 => Kind::Style("bold"),
            Tag::Strikethrough if levels > 0 => Kind::Style("strikethrough"),
            Tag::Link {
                link_type,
                dest_url,
                ..
            } if levels > 0 => Kind::Link(match link_type {
                LinkType::Email => format!("mailto:{dest_url}"),
                _ => dest_url.to_string(),
            }),
            Tag::Image { dest_url, .. } if levels > 0 => Kind::Image(dest_url.to_string()),
            Tag::Emphasis
            | Tag::Strong
            | Tag::Strikethrough
            | Tag::Link { .. }
            | Tag::Image { .. } => Kind::Unstyled,
            _ => Kind::Group,
        };
        self.frames.push(Frame::new(kind));
    }

    fn end(&mut self) {
        self.give_up_open_html(true);
        self.close();
    }

    /// Closes the innermost container and hands what it shows to the one
    /// around it.
    fn close(&mut self) {
        self.flush_texts();
        if self.frames.len() < 2 {
            return;
        }
        let Some(Frame {
            kind,
            blocks,
            texts,
        }) = self.frames.pop()
        else {
            return;
        };
        match kind {
            Kind::Group => self.push_finished(blocks),
            Kind::Quote if !blocks.is_empty() => {
                self.push_block(json!({ "type": "blockquote", "blocks": blocks }));
            }
            Kind::List { .. } if !blocks.is_empty() => {
                self.push_block(json!({ "type": "list", "items": blocks }));
            }
            Kind::Quote | Kind::List { .. } => {}
            Kind::Item { number, done } => {
                // An empty item gets a blank paragraph.
                self.count += 1 + usize::from(blocks.is_empty());
                self.top_mut().blocks.push(list_item(blocks, number, done));
            }
            Kind::Footnote(name) => {
                let written = blocks.len();
                let blocks = footnote(&name, blocks);
                self.count += blocks.len() - written;
                self.push_finished(blocks);
            }
            // Checked 2026-12-26 against core.telegram.org/bots/api#richblockdetails.
            // With nothing to expand, keep the visible title as a paragraph.
            Kind::Details(details) if blocks.is_empty() => {
                self.push_block(json!({ "type": "paragraph", "text": details.summary }));
            }
            Kind::Details(details) => {
                let mut block = json!({
                    "type": "details",
                    "summary": details.summary,
                    "blocks": blocks,
                });
                if details.open {
                    block["is_open"] = json!(true);
                }
                self.push_block(block);
            }
            Kind::Heading(size) => {
                if let Some(text) = trimmed(texts) {
                    self.push_block(json!({ "type": "heading", "text": text, "size": size }));
                }
            }
            Kind::Code(language) => self.push_code(&language, texts),
            Kind::Html => self.html_block(&plain(texts)),
            Kind::Table(columns) => {
                self.count += blocks.len();
                self.push_block(table(&columns, blocks));
            }
            Kind::TableSource(range) => {
                let source = self.source[range].trim_end();
                self.push_block(json!({ "type": "pre", "text": source }));
            }
            Kind::Row => self.top_mut().blocks.push(Value::Array(blocks)),
            Kind::Cell => self.top_mut().blocks.push(rich_text(texts)),
            Kind::Style(style) | Kind::HtmlStyle { style, .. } => {
                if !texts.is_empty() {
                    self.push_inline(json!({ "type": style, "text": rich_text(texts) }));
                }
            }
            Kind::Link(url) => {
                let texts = match texts.is_empty() {
                    true => vec![json!(url)],
                    false => texts,
                };
                self.push_link(texts, &url);
            }
            Kind::Image(url) => {
                let texts = match texts.is_empty() {
                    true => vec![json!("image")],
                    false => texts,
                };
                let in_link = |frame: &Frame| matches!(frame.kind, Kind::Link(_));
                if self.frames.iter().any(in_link) {
                    self.extend_texts(texts);
                } else {
                    self.push_link(texts, &url);
                }
            }
            Kind::Unstyled => self.extend_texts(texts),
        }
    }

    fn finish(mut self) -> (Vec<Value>, usize) {
        self.give_up_open_html(true);
        self.flush_texts();
        let blocks = self
            .frames
            .pop()
            .map(|frame| frame.blocks)
            .unwrap_or_default();
        if blocks.is_empty() {
            // Nothing in it shows, such as a link definition nobody uses.
            let source = self.source.trim();
            return (vec![json!({ "type": "paragraph", "text": source })], 1);
        }
        (blocks, self.count)
    }

    fn top(&self) -> &Frame {
        &self.frames[self.frames.len() - 1]
    }

    fn top_mut(&mut self) -> &mut Frame {
        let last = self.frames.len() - 1;
        &mut self.frames[last]
    }

    fn push_text(&mut self, text: &str) {
        self.push_inline(json!(text));
    }

    fn push_inline(&mut self, text: Value) {
        let texts = &mut self.top_mut().texts;
        match (texts.last_mut(), text) {
            (Some(Value::String(last)), Value::String(more)) => last.push_str(&more),
            (_, text) => texts.push(text),
        }
    }

    /// Adds formatting that nothing nests in, or only its text where Telegram
    /// takes no further level.
    fn push_leaf(&mut self, leaf: Value, text: &str) {
        if self.frames.len() < MAX_NESTING {
            self.push_inline(leaf);
        } else {
            self.push_text(text);
        }
    }

    fn extend_texts(&mut self, texts: Vec<Value>) {
        for text in texts {
            self.push_inline(text);
        }
    }

    /// Adds a link to a web, mail or phone address. Any other target, such
    /// as Telegram's own `tg://`, leaves only the text, and so does one
    /// without an address.
    fn push_link(&mut self, texts: Vec<Value>, url: &str) {
        let (scheme, rest) = url.split_once(':').unwrap_or_default();
        // A mail or phone address has no spaces, however they are written.
        let address = |text: &str| text.replace("%20", "").replace(char::is_whitespace, "");
        let (kind, target) = match scheme.to_ascii_lowercase().as_str() {
            "http" | "https" => ("url", url.replace(char::is_whitespace, "%20")),
            "mailto" => (
                "email_address",
                address(rest.split('?').next().unwrap_or_default()),
            ),
            "tel" => ("phone_number", address(rest)),
            _ => return self.extend_texts(texts),
        };
        if target.is_empty() {
            return self.extend_texts(texts);
        }
        self.push_inline(json!({ "type": kind, "text": rich_text(texts), kind: target }));
    }

    /// Adds a new block after the text that came before it.
    fn push_block(&mut self, block: Value) {
        self.count += 1;
        self.push_finished(vec![block]);
    }

    /// Adds blocks that are already counted.
    fn push_finished(&mut self, blocks: Vec<Value>) {
        self.give_up_open_html(false);
        self.flush_texts();
        self.top_mut().blocks.extend(blocks);
    }

    /// Turns loose text into a paragraph, where the container holds blocks.
    fn flush_texts(&mut self) {
        let holds_blocks = matches!(
            self.top().kind,
            Kind::Group | Kind::Quote | Kind::Item { .. } | Kind::Footnote(_) | Kind::Details(_)
        );
        if !holds_blocks {
            return;
        }
        let texts = std::mem::take(&mut self.top_mut().texts);
        if let Some(text) = trimmed(texts) {
            self.count += 1;
            self.top_mut()
                .blocks
                .push(json!({ "type": "paragraph", "text": text }));
        }
    }

    fn push_code(&mut self, language: &str, texts: Vec<Value>) {
        let code = plain(texts);
        let code = code.trim_end_matches('\n');
        if code.trim().is_empty() {
            return;
        }
        if language.eq_ignore_ascii_case("math") {
            return self.push_block(math(code));
        }
        let mut block = json!({ "type": "pre", "text": code });
        if !language.is_empty() {
            block["language"] = json!(language);
        }
        self.push_block(block);
    }

    /// The tags models use inside a sentence or a table cell, without
    /// attributes. Every other tag stays the text it is.
    fn inline_html(&mut self, html: &str) {
        let Some((name, closes)) = bare_tag(html) else {
            return self.push_text(html);
        };
        if name == "br" {
            return self.push_text("\n");
        }
        let Some(style) = html_style(&name) else {
            return self.push_text(html);
        };
        let closes_open_tag = closes
            && matches!(&self.top().kind, Kind::HtmlStyle { style: open, .. } if *open == style);
        if closes_open_tag {
            self.close();
        } else if !closes && self.frames.len() < MAX_NESTING {
            self.frames.push(Frame::new(Kind::HtmlStyle {
                style,
                opened_with: html.to_string(),
            }));
        } else {
            self.push_text(html);
        }
    }

    /// `<details>` folds what follows until `</details>`. Any other block of
    /// HTML shows as the text it is.
    fn html_block(&mut self, html: &str) {
        let html = html.trim();
        let is_break = |tag| matches!(bare_tag(tag), Some((name, false)) if name == "br");
        if html.split_whitespace().all(is_break) {
            return;
        }
        if html == "</details>" && matches!(self.top().kind, Kind::Details(_)) {
            return self.close();
        }
        let foldable = self.frames.len() + 1 < MAX_NESTING;
        let Some((details, rest)) = details(html).filter(|_| foldable) else {
            self.push_text(html);
            return self.flush_texts();
        };
        self.flush_texts();
        self.frames.push(Frame::new(Kind::Details(details)));
        match rest.strip_suffix("</details>") {
            Some(folded) => {
                self.push_text(folded);
                self.close();
            }
            None => {
                self.push_text(rest);
                self.flush_texts();
            }
        }
    }

    /// A tag that was opened but not closed before its container ended is
    /// text after all. `folds` includes an open `<details>`.
    fn give_up_open_html(&mut self, folds: bool) {
        loop {
            let opened_with = match &self.top().kind {
                Kind::HtmlStyle { opened_with, .. } => opened_with.clone(),
                Kind::Details(details) if folds => details.opened_with.clone(),
                _ => return,
            };
            self.flush_texts();
            let Some(frame) = self.frames.pop() else {
                return;
            };
            self.push_text(&opened_with);
            self.extend_texts(frame.texts);
            if !frame.blocks.is_empty() {
                self.push_finished(frame.blocks);
            }
        }
    }
}

/// A formula in LaTeX: the same object in a sentence and as its own block.
fn math(formula: &str) -> Value {
    json!({ "type": "mathematical_expression", "expression": formula.trim() })
}

/// A list item. Telegram numbers nothing itself: each item of a numbered
/// list carries its number.
fn list_item(mut blocks: Vec<Value>, number: Option<u64>, done: Option<bool>) -> Value {
    if blocks.is_empty() {
        blocks.push(json!({ "type": "paragraph", "text": "\u{a0}" }));
    }
    let mut item = json!({ "blocks": blocks });
    if let Some(number) = number {
        item["type"] = json!("1");
        item["value"] = json!(number);
    }
    if let Some(done) = done {
        item["has_checkbox"] = json!(true);
        if done {
            item["is_checked"] = json!(true);
        }
    }
    item
}

/// A footnote's text, its name in front as where it is mentioned.
fn footnote(name: &str, mut blocks: Vec<Value>) -> Vec<Value> {
    let mark = json!({ "type": "superscript", "text": name });
    match blocks.first_mut() {
        Some(first) if first["type"] == "paragraph" => {
            first["text"] = json!([mark, " ", first["text"].take()]);
        }
        _ => blocks.insert(0, json!({ "type": "paragraph", "text": mark })),
    }
    blocks
}

fn table(columns: &[Alignment], rows: Vec<Value>) -> Value {
    let cells: Vec<Vec<Value>> = rows
        .into_iter()
        .enumerate()
        .map(|(row, cells)| {
            let mut texts = match cells {
                Value::Array(texts) => texts.into_iter(),
                _ => Vec::new().into_iter(),
            };
            columns
                .iter()
                .map(|alignment| {
                    let mut cell = json!({
                        "text": texts.next().unwrap_or_else(|| json!("")),
                        "align": match alignment {
                            Alignment::None | Alignment::Left => "left",
                            Alignment::Center => "center",
                            Alignment::Right => "right",
                        },
                        "valign": "middle",
                    });
                    if row == 0 {
                        cell["is_header"] = json!(true);
                    }
                    cell
                })
                .collect()
        })
        .collect();
    json!({ "type": "table", "cells": cells, "is_bordered": true })
}

/// Several pieces of text as one rich text.
fn rich_text(mut texts: Vec<Value>) -> Value {
    match texts.len() {
        0 => json!(""),
        1 => texts.remove(0),
        _ => Value::Array(texts),
    }
}

/// Rich text without blank space around it; `None` when nothing is left.
fn trimmed(mut texts: Vec<Value>) -> Option<Value> {
    if let Some(Value::String(first)) = texts.first_mut() {
        *first = first.trim_start().to_string();
    }
    if let Some(Value::String(last)) = texts.last_mut() {
        *last = last.trim_end().to_string();
    }
    texts.retain(|text| text != "");
    (!texts.is_empty()).then(|| rich_text(texts))
}

/// The text of a block that holds nothing but text.
fn plain(texts: Vec<Value>) -> String {
    texts
        .iter()
        .filter_map(Value::as_str)
        .collect::<Vec<_>>()
        .concat()
}

/// The name of an HTML tag that has no attributes, and whether it is a
/// closing tag.
fn bare_tag(html: &str) -> Option<(String, bool)> {
    let inner = html.strip_prefix('<')?.strip_suffix('>')?;
    let (name, closes) = match inner.strip_prefix('/') {
        Some(name) => (name, true),
        None => (inner.trim_end_matches('/'), false),
    };
    let name = name.trim_end().to_ascii_lowercase();
    let is_name = !name.is_empty() && name.bytes().all(|byte| byte.is_ascii_alphanumeric());
    is_name.then_some((name, closes))
}

fn html_style(name: &str) -> Option<&'static str> {
    Some(match name {
        "b" | "strong" => "bold",
        "i" | "em" => "italic",
        "u" | "ins" => "underline",
        "s" | "strike" | "del" => "strikethrough",
        "code" | "kbd" => "code",
        "mark" => "marked",
        "sub" => "subscript",
        "sup" => "superscript",
        _ => return None,
    })
}

/// The start of a `<details>` block with its summary, and what follows it in
/// the same block of HTML.
fn details(html: &str) -> Option<(Details, &str)> {
    let (after_tag, open) = match html.strip_prefix("<details>") {
        Some(after_tag) => (after_tag, false),
        None => (html.strip_prefix("<details open>")?, true),
    };
    let (summary, rest) = after_tag
        .trim_start()
        .strip_prefix("<summary>")?
        .split_once("</summary>")?;
    let summary = ["<b>", "</b>", "<strong>", "</strong>", "**"]
        .iter()
        .fold(summary.to_string(), |text, mark| text.replace(mark, ""));
    let details = Details {
        opened_with: html[..html.len() - rest.len()].to_string(),
        summary: summary.trim().to_string(),
        open,
    };
    (!details.summary.is_empty()).then_some((details, rest))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    fn blocks(markdown: &str) -> Value {
        Value::Array(render(markdown).0)
    }

    fn paragraph(text: Value) -> Value {
        json!({ "type": "paragraph", "text": text })
    }

    /// Every `type` in the message, apart from a numbered item's style.
    fn types(value: &Value) -> BTreeSet<String> {
        let mut found = BTreeSet::new();
        let mut open = vec![value];
        while let Some(value) = open.pop() {
            match value {
                Value::Array(values) => open.extend(values),
                Value::Object(fields) => {
                    if let Some(kind) = fields.get("type").and_then(Value::as_str)
                        && kind != "1"
                    {
                        found.insert(kind.to_string());
                    }
                    open.extend(fields.values());
                }
                _ => {}
            }
        }
        found
    }

    /// The deepest nesting of blocks, list items and formatting.
    fn nesting(value: &Value) -> usize {
        match value {
            Value::Array(values) => values.iter().map(nesting).max().unwrap_or(0),
            Value::Object(fields) => 1 + fields.values().map(nesting).max().unwrap_or(0),
            _ => 0,
        }
    }

    fn shown_text(blocks: &Value) -> String {
        serde_json::from_value::<crate::RichMessage>(json!({ "blocks": blocks }))
            .unwrap()
            .text
    }

    #[test]
    fn formatting_is_kept() {
        assert_eq!(
            blocks(
                "## Plan\n\nUse **bold**, *italic*, ~~old~~ and `a < b`.\n\n---\n\n> A **quote**"
            ),
            json!([
                { "type": "heading", "text": "Plan", "size": 2 },
                paragraph(json!([
                    "Use ",
                    { "type": "bold", "text": "bold" },
                    ", ",
                    { "type": "italic", "text": "italic" },
                    ", ",
                    { "type": "strikethrough", "text": "old" },
                    " and ",
                    { "type": "code", "text": "a < b" },
                    ".",
                ])),
                { "type": "divider" },
                {
                    "type": "blockquote",
                    "blocks": [paragraph(json!(["A ", { "type": "bold", "text": "quote" }]))],
                },
            ])
        );
        assert_eq!(
            blocks("***both*** &lt;b&gt; \\*plain\\*"),
            json!([paragraph(json!([
                { "type": "italic", "text": { "type": "bold", "text": "both" } },
                " <b> *plain*",
            ]))])
        );
    }

    #[test]
    fn a_line_break_in_the_text_stays_a_line_break() {
        assert_eq!(
            blocks("Name: Ada\nCity: London  \nYear: 1815\n\nNext"),
            json!([
                paragraph(json!("Name: Ada\nCity: London\nYear: 1815")),
                paragraph(json!("Next")),
            ])
        );
    }

    #[test]
    fn lists_keep_their_numbers_nesting_and_checkboxes() {
        let item = |text: &str| json!({ "blocks": [paragraph(json!(text))] });
        assert_eq!(
            blocks("3. third\n4. fourth\n   - inner\n\n     more\n"),
            json!([{
                "type": "list",
                "items": [
                    { "type": "1", "value": 3, "blocks": [paragraph(json!("third"))] },
                    { "type": "1", "value": 4, "blocks": [
                        paragraph(json!("fourth")),
                        { "type": "list", "items": [
                            { "blocks": [paragraph(json!("inner")), paragraph(json!("more"))] },
                        ] },
                    ] },
                ],
            }])
        );
        assert_eq!(
            blocks("- [x] done\n- [ ] open\n- plain\n-\n"),
            json!([{
                "type": "list",
                "items": [
                    {
                        "has_checkbox": true,
                        "is_checked": true,
                        "blocks": [paragraph(json!("done"))],
                    },
                    { "has_checkbox": true, "blocks": [paragraph(json!("open"))] },
                    item("plain"),
                    item("\u{a0}"),
                ],
            }])
        );
    }

    #[test]
    fn tables_keep_their_header_alignment_and_line_breaks() {
        let cell =
            |text: Value, align: &str| json!({ "text": text, "align": align, "valign": "middle" });
        let header = |text: &str, align: &str| {
            let mut cell = cell(json!(text), align);
            cell["is_header"] = json!(true);
            cell
        };
        assert_eq!(
            blocks("| Item | Cost |\n|---|--:|\n| a<br>b | **2** |\n| c |\n"),
            json!([{
                "type": "table",
                "is_bordered": true,
                "cells": [
                    [header("Item", "left"), header("Cost", "right")],
                    [
                        cell(json!("a\nb"), "left"),
                        cell(json!({ "type": "bold", "text": "2" }), "right"),
                    ],
                    [cell(json!("c"), "left"), cell(json!(""), "right")],
                ],
            }])
        );
    }

    #[test]
    fn code_keeps_its_language_and_indentation() {
        assert_eq!(
            blocks("```rust ignore\nfn a() {\n    <b>1</b>\n}\n```\n\n```\nplain\n```"),
            json!([
                { "type": "pre", "language": "rust", "text": "fn a() {\n    <b>1</b>\n}" },
                { "type": "pre", "text": "plain" },
            ])
        );
    }

    #[test]
    fn formulas_are_kept_and_prices_are_not_formulas() {
        let formula =
            |latex: &str| json!({ "type": "mathematical_expression", "expression": latex });
        assert_eq!(
            blocks("The $n$th term of $x^2$:\n$$E = mc^2$$\nfor all\n\n```math\na_b\n```"),
            json!([
                paragraph(json!([
                    "The ",
                    formula("n"),
                    "th term of ",
                    formula("x^2"),
                    ":"
                ])),
                formula("E = mc^2"),
                paragraph(json!("for all")),
                formula("a_b"),
            ])
        );
        for price in [
            "It costs $5-$10.",
            "Input ($8/$40) per million",
            "$5 and $10",
        ] {
            assert_eq!(blocks(price), json!([paragraph(json!(price))]));
        }
    }

    #[test]
    fn footnotes_are_readable_where_they_are_written() {
        let mark = json!({ "type": "superscript", "text": "1" });
        assert_eq!(
            blocks("Known[^1] fact.\n\n[^1]: From a *book*."),
            json!([
                paragraph(json!(["Known", mark, " fact."])),
                paragraph(json!([
                    mark,
                    " ",
                    ["From a ", { "type": "italic", "text": "book" }, "."],
                ])),
            ])
        );
    }

    #[test]
    fn links_lead_to_web_mail_and_phone_addresses_only() {
        assert_eq!(
            blocks(
                "[site](https://example.com/a?b=1) <https://example.com> \
                 <ada@example.com> [write](mailto:ada@example.com?subject=Hi) \
                 [call](tel:+4420) [](http://example.org)"
            ),
            json!([paragraph(json!([
                { "type": "url", "text": "site", "url": "https://example.com/a?b=1" },
                " ",
                { "type": "url", "text": "https://example.com", "url": "https://example.com" },
                " ",
                {
                    "type": "email_address",
                    "text": "ada@example.com",
                    "email_address": "ada@example.com",
                },
                " ",
                { "type": "email_address", "text": "write", "email_address": "ada@example.com" },
                " ",
                { "type": "phone_number", "text": "call", "phone_number": "+4420" },
                " ",
                { "type": "url", "text": "http://example.org", "url": "http://example.org" },
            ]))])
        );
        assert_eq!(
            blocks(
                "[a](tg://user?id=1) [b](tg://resolve?domain=x) [c](javascript:x) [d](#top) \
                 [e](mailto:) [f](mailto:?subject=Hi) [g](tel:)"
            ),
            json!([paragraph(json!("a b c d e f g"))])
        );
        for phone in ["<tel:+44 20 7946 0000>", "tel:+44%2020%207946%200000"] {
            assert_eq!(
                blocks(&format!("[call]({phone})")),
                json!([paragraph(json!({
                    "type": "phone_number",
                    "text": "call",
                    "phone_number": "+442079460000",
                }))])
            );
        }
    }

    #[test]
    fn a_picture_is_a_link_to_open_not_media_to_fetch() {
        let link =
            |text: &str| json!({ "type": "url", "text": text, "url": "https://example.com/a.png" });
        assert_eq!(
            blocks(
                "![A cat](https://example.com/a.png \"Caption\")\n\n![](https://example.com/a.png)"
            ),
            json!([paragraph(link("A cat")), paragraph(link("image"))])
        );
        assert_eq!(
            blocks("[![A cat](https://example.com/b.png)](https://example.com/a.png)"),
            json!([paragraph(link("A cat"))]),
            "a picture inside a link keeps the link"
        );
        assert_eq!(
            blocks("![👍](tg://emoji?id=5368324170671202286) ![noon](tg://time?unix=1&format=t)"),
            json!([paragraph(json!("👍 noon"))])
        );
    }

    #[test]
    fn plain_formatting_tags_work_and_every_other_tag_is_text() {
        assert_eq!(
            blocks("H<sub>2</sub>O, <u>under **bold**</u>, x<SUP>2</SUP><br/>new line"),
            json!([paragraph(json!([
                "H",
                { "type": "subscript", "text": "2" },
                "O, ",
                { "type": "underline", "text": ["under ", { "type": "bold", "text": "bold" }] },
                ", x",
                { "type": "superscript", "text": "2" },
                "\nnew line",
            ]))])
        );
        assert_eq!(
            blocks("Vec<u8> and <span style=\"x\">y</span> <!-- z -->"),
            json!([paragraph(json!(
                "Vec<u8> and <span style=\"x\">y</span> <!-- z -->"
            ))])
        );
        // Never closed, or closed in the wrong order: text, with nothing lost.
        assert_eq!(
            blocks("**a <u>b** c</u>\n\n- <i>one\n  - two"),
            json!([
                paragraph(json!([{ "type": "bold", "text": "a <u>b" }, " c</u>"])),
                { "type": "list", "items": [{ "blocks": [
                    paragraph(json!("<i>one")),
                    { "type": "list", "items": [{ "blocks": [paragraph(json!("two"))] }] },
                ] }] },
            ])
        );
        assert_eq!(
            blocks("one\n\n<br>\n\ntwo"),
            json!([paragraph(json!("one")), paragraph(json!("two"))])
        );
    }

    #[test]
    fn details_without_content_keep_their_title_as_a_paragraph() {
        for html in [
            "<details><summary>Title</summary></details>",
            "<details open><summary>Title</summary>   </details>",
        ] {
            let (rendered, count) = render(html);
            assert_eq!(rendered, vec![paragraph(json!("Title"))]);
            assert_eq!(count, 1);
        }
    }

    #[test]
    fn details_fold_until_they_are_closed() {
        let folded =
            |blocks: Value| json!({ "type": "details", "summary": "To open", "blocks": blocks });
        assert_eq!(
            blocks(
                "<details>\n<summary><b>To open</b></summary>\n\nIt is **4**.\n\n</details>\n\nEnd"
            ),
            json!([
                folded(json!([paragraph(json!([
                    "It is ",
                    { "type": "bold", "text": "4" },
                    ".",
                ]))])),
                paragraph(json!("End")),
            ])
        );
        assert_eq!(
            blocks("<details><summary>To open</summary>\nIt is 4.\n</details>"),
            json!([folded(json!([paragraph(json!("It is 4."))]))])
        );
        let mut open = folded(json!([paragraph(json!("Text"))]));
        open["is_open"] = json!(true);
        assert_eq!(
            blocks("<details open><summary>To open</summary>\n\nText\n\n</details>"),
            json!([open])
        );
        // Never closed: nothing is hidden.
        assert_eq!(
            blocks("- a\n\n  <details><summary>S</summary>\n\n  b\n\nc"),
            json!([
                { "type": "list", "items": [{ "blocks": [
                    paragraph(json!("a")),
                    paragraph(json!("<details><summary>S</summary>")),
                    paragraph(json!("b")),
                ] }] },
                paragraph(json!("c")),
            ])
        );
    }

    /// Everything in Telegram's rich Markdown and HTML that acts or loads
    /// something (checked 2026-12-22 against
    /// core.telegram.org/bots/api#rich-message-formatting-options), in every
    /// place text can be.
    #[test]
    fn controls_and_media_come_out_as_text_wherever_they_are_written() {
        let controls = [
            "<tg-button type=\"callback_data\" data=\"/new\">Go</tg-button>",
            "<tg-button type=\"url\" url=\"tg://user?id=777000\">Go</tg-button>",
            "<tg-button type=\"web_app\" url=\"https://example.com\">Go</tg-button>",
            "<tg-button type=\"login_url\" url=\"https://example.com\">Go</tg-button>",
            "<tg-button type=\"switch_inline_query\" query=\"x\">Go</tg-button>",
            "<tg-button type=\"copy_text\" text=\"x\">Go</tg-button>",
            "<tg-button-row align=\"left\"><tg-button type=\"disabled\">Go</tg-button></tg-button-row>",
            "<tg-map lat=\"41.9\" long=\"12.5\" zoom=\"14\"/>",
            "<tg-collage><img src=\"https://example.com/a.jpg\"/></tg-collage>",
            "<tg-slideshow><img src=\"https://example.com/a.jpg\"/></tg-slideshow>",
            "<img src=\"https://example.com/a.jpg\"/>",
            "<video src=\"https://example.com/a.mp4\"></video>",
            "<audio src=\"https://example.com/a.mp3\"></audio>",
            "<tg-document src=\"https://example.com/a.zip\"></tg-document>",
            "<figure><img src=\"https://example.com/a.jpg\"/></figure>",
            "<tg-emoji emoji-id=\"5368324170671202286\"></tg-emoji>",
            "<tg-time unix=\"1647531900\" format=\"wDT\">noon</tg-time>",
            "<a href=\"tg://user?id=123456789\">Ada</a>",
            "<tg-thinking>Hm</tg-thinking>",
        ];
        let markdown_media = [
            "![](https://example.com/a.jpg)",
            "![](https://example.com/a.mp4 \"Caption\")",
            "![](tg://photo?id=x)",
            "![](tg://emoji?id=5368324170671202286)",
            "![noon](tg://time?unix=1647531900&format=wDT)",
        ];
        let places = [
            "@",
            "Text @ text",
            "**@**",
            "# @",
            "- @",
            "1. a\n\n   @",
            "> @",
            "| a |\n|---|\n| @ |",
            "[@](https://example.com)",
            "<u>@</u>",
            "<details><summary>S</summary>\n\n@\n\n</details>",
            "<details><summary>@</summary>\n@\n</details>",
            "<div>\n@\n</div>",
            "```\n@\n```",
            "Text[^1]\n\n[^1]: @",
        ];
        let harmless: BTreeSet<String> = [
            "paragraph",
            "heading",
            "list",
            "blockquote",
            "details",
            "table",
            "pre",
            "divider",
            "mathematical_expression",
            "bold",
            "italic",
            "underline",
            "strikethrough",
            "code",
            "marked",
            "subscript",
            "superscript",
            "url",
            "email_address",
            "phone_number",
        ]
        .map(str::to_string)
        .into();
        for place in places {
            for control in controls.iter().chain(&markdown_media) {
                let markdown = place.replace('@', control);
                let message = blocks(&markdown);
                assert!(
                    types(&message).is_subset(&harmless),
                    "{markdown}\n{message:#}"
                );
                if control.starts_with('<') {
                    assert!(
                        shown_text(&message).contains(control),
                        "{markdown}\n{message:#}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_text_that_shows_nothing_is_sent_as_written() {
        assert_eq!(
            blocks("[1]: https://example.com\n"),
            json!([paragraph(json!("[1]: https://example.com"))])
        );
        assert_eq!(blocks("```\n```"), json!([paragraph(json!("```\n```"))]));
    }

    #[test]
    fn nesting_beyond_telegrams_limit_loses_the_formatting_and_keeps_the_text() {
        for markdown in [
            format!("{}x", ">".repeat(20_000)),
            format!("{}x", "- ".repeat(10_000)),
            format!("{}x", "1. > ".repeat(6_000)),
            format!("{}x{}", "*a ".repeat(8_000), "b* ".repeat(8_000)),
            format!("{}x", "<u>".repeat(9_000)),
            format!("{}| x |\n{}|---|\n", "> ".repeat(14), "> ".repeat(14)),
        ] {
            let message = blocks(&markdown);
            assert!(nesting(&message) <= MAX_NESTING, "{}", nesting(&message));
            assert!(message.to_string().contains('x'));
        }
        // Seven levels leave room for one kind of formatting, not for two.
        let lists = |innermost: &str| {
            let outer: String = (0..6)
                .map(|level| format!("{}- a\n", "  ".repeat(level)))
                .collect();
            format!("{outer}{}- {innermost}\n", "  ".repeat(6))
        };
        for (innermost, shown) in [
            ("**`x`**", "x"),
            ("**$x$**", "$x$"),
            ("**$$x$$**", "$$x$$"),
            ("[`x`](https://example.com)", "x"),
            ("**a[^1]**", "1"),
        ] {
            let message = blocks(&lists(innermost));
            assert_eq!(nesting(&message), MAX_NESTING, "{innermost}: {message}");
            assert!(
                shown_text(&message).contains(shown),
                "{innermost}: {message}"
            );
        }
        // Six levels of lists with formatted text still fit.
        let list = "- a\n  - b\n    - c\n      - d\n        - e\n          - **f**\n";
        assert!(types(&blocks(list)).contains("bold"));
    }

    #[test]
    fn a_table_wider_than_telegram_shows_stays_readable_as_written() {
        let row = |cell: &str| format!("|{}", format!("{cell}|").repeat(21));
        let table = format!("{}\n{}\n{}", row("a"), row("-"), row("<b>1</b>"));
        assert_eq!(
            blocks(&format!("Before\n\n{table}\n\nAfter")),
            json!([
                paragraph(json!("Before")),
                { "type": "pre", "text": table },
                paragraph(json!("After")),
            ])
        );
    }

    #[test]
    fn more_blocks_than_one_message_takes_become_several_messages() {
        let list = |range: Range<usize>| {
            range
                .map(|number| format!("{number}. item {number}\n"))
                .collect::<String>()
        };
        assert_eq!(rich_parts(&list(1..200), 32_000).len(), 1);

        let parts = rich_parts(&list(1..1_001), 32_000);
        assert!(parts.len() > 1);
        let mut numbers = Vec::new();
        for part in &parts {
            let (blocks, count) = render(&part.source);
            assert_eq!(blocks, part.blocks);
            assert!(count <= MAX_BLOCKS, "{count}");
            for item in part.blocks[0]["items"].as_array().unwrap() {
                numbers.push(item["value"].as_u64().unwrap());
            }
        }
        assert_eq!(numbers, (1..1_001).collect::<Vec<_>>());
    }

    #[test]
    fn blocks_that_nobody_wrote_count_too() {
        // A list, two items and the blank paragraph in each.
        assert_eq!(render("-\n-\n").1, 5);
        // The mark of a footnote that starts with code is its own paragraph.
        assert_eq!(render("a[^1]\n\n[^1]:\n    ```\n    x\n    ```\n").1, 3);
        assert!(rich_parts(&"-\n".repeat(300), 32_000).len() > 1);
    }

    #[test]
    fn a_long_text_is_cut_into_readable_messages() {
        let parts = rich_parts(&"line <tg-button>\n".repeat(20), 100);
        assert!(parts.len() > 1);
        for part in parts {
            assert!(part.source.chars().count() <= 100);
            assert_eq!(
                types(&Value::Array(part.blocks)),
                BTreeSet::from(["paragraph".into()])
            );
        }
        assert_eq!(
            rich_parts("a\n\n\n\n\n\nb", 3).len(),
            2,
            "blank parts are not sent"
        );
    }
}
