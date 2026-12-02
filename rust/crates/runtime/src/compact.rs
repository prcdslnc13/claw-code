use crate::session::{ContentBlock, ConversationMessage, MessageRole, Session};

const COMPACT_CONTINUATION_PREAMBLE: &str =
    "This session is being continued from a previous conversation that ran out of context. The summary below covers the earlier portion of the conversation.\n\n";
const COMPACT_RECENT_MESSAGES_NOTE: &str = "Recent messages are preserved verbatim.";
// Why: no "do not recap" clause. It also stopped models from summarising
// their findings in the next answer, and the user never sees this summary,
// so the answer must carry them. `COMPACT_DIRECT_RESUME_INSTRUCTION_V1` is
// the earlier wording, kept so summaries written with it still parse
// (`extract_existing_compacted_summary`). The preamble must not change:
// cherryd matches it by prefix (cherryd `model.rs`, `COMPACTION_PREAMBLE`).
const COMPACT_DIRECT_RESUME_INSTRUCTION: &str = "Continue the conversation from where it left off without asking the user any further questions. Resume directly — do not acknowledge the summary or preface with continuation text. The user cannot see this summary, so state your findings in full when you report.";
const COMPACT_DIRECT_RESUME_INSTRUCTION_V1: &str = "Continue the conversation from where it left off without asking the user any further questions. Resume directly — do not acknowledge the summary, do not recap what was happening, and do not preface with continuation text.";

/// Thresholds controlling when and how a session is compacted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactionConfig {
    pub preserve_recent_messages: usize,
    pub max_estimated_tokens: usize,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            preserve_recent_messages: 4,
            max_estimated_tokens: 10_000,
        }
    }
}

/// Result of compacting a session into a summary plus preserved tail messages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionResult {
    pub summary: String,
    pub formatted_summary: String,
    pub compacted_session: Session,
    pub removed_message_count: usize,
}

/// Roughly estimates the token footprint of the current session transcript.
#[must_use]
pub fn estimate_session_tokens(session: &Session) -> usize {
    estimate_messages_tokens(&session.messages)
}

/// Same chars/4 estimate as [`estimate_session_tokens`], for the system
/// prompt parts a request carries.
#[must_use]
pub fn estimate_system_prompt_tokens(parts: &[String]) -> usize {
    parts.iter().map(|part| part.len() / 4 + 1).sum()
}

/// Same estimate as [`estimate_session_tokens`], for a slice of messages.
pub(crate) fn estimate_messages_tokens(messages: &[ConversationMessage]) -> usize {
    messages.iter().map(estimate_message_tokens).sum()
}

/// Returns `true` when the session exceeds the configured compaction budget.
#[must_use]
pub fn should_compact(session: &Session, config: CompactionConfig) -> bool {
    let start = compacted_summary_prefix_len(session);
    let compactable = &session.messages[start..];

    compactable.len() > config.preserve_recent_messages
        && compactable
            .iter()
            .map(estimate_message_tokens)
            .sum::<usize>()
            >= config.max_estimated_tokens
}

/// Normalizes a compaction summary into user-facing continuation text.
#[must_use]
pub fn format_compact_summary(summary: &str) -> String {
    let without_analysis = strip_tag_block(summary, "analysis");
    let formatted = if let Some(content) = extract_tag_block(&without_analysis, "summary") {
        without_analysis.replace(
            &format!("<summary>{content}</summary>"),
            &format!("Summary:\n{}", content.trim()),
        )
    } else {
        without_analysis
    };

    collapse_blank_lines(&formatted).trim().to_string()
}

/// Builds the synthetic system message used after session compaction.
#[must_use]
pub fn get_compact_continuation_message(
    summary: &str,
    suppress_follow_up_questions: bool,
    recent_messages_preserved: bool,
) -> String {
    let mut base = format!(
        "{COMPACT_CONTINUATION_PREAMBLE}{}",
        format_compact_summary(summary)
    );

    if recent_messages_preserved {
        base.push_str("\n\n");
        base.push_str(COMPACT_RECENT_MESSAGES_NOTE);
    }

    if suppress_follow_up_questions {
        base.push('\n');
        base.push_str(COMPACT_DIRECT_RESUME_INSTRUCTION);
    }

    base
}

/// Compacts a session by summarizing older messages and preserving the recent tail.
#[must_use]
pub fn compact_session(session: &Session, config: CompactionConfig) -> CompactionResult {
    if !should_compact(session, config) {
        return CompactionResult {
            summary: String::new(),
            formatted_summary: String::new(),
            compacted_session: session.clone(),
            removed_message_count: 0,
        };
    }

    let existing_summary = session
        .messages
        .first()
        .and_then(extract_existing_compacted_summary);
    let compacted_prefix_len = usize::from(existing_summary.is_some());
    let raw_keep_from = session
        .messages
        .len()
        .saturating_sub(config.preserve_recent_messages);
    // Ensure we do not split a tool-use / tool-result pair at the compaction
    // boundary. If the first preserved message is a user message whose first
    // block is a ToolResult, the assistant message with the matching ToolUse
    // was slated for removal — that produces an orphaned tool role message on
    // the OpenAI-compat path (400: tool message must follow assistant with
    // tool_calls). Walk the boundary back until we start at a safe point.
    let keep_from = {
        let mut k = raw_keep_from;
        // If the first preserved message is a tool-result turn, ensure its
        // paired assistant tool-use turn is preserved too. Without this fix,
        // the OpenAI-compat adapter sends an orphaned 'tool' role message
        // with no preceding assistant 'tool_calls', which providers reject
        // with a 400. We walk back only if the immediately preceding message
        // is NOT an assistant message that contains a ToolUse block (i.e. the
        // pair is actually broken at the boundary).
        loop {
            if k == 0 || k <= compacted_prefix_len {
                break;
            }
            let first_preserved = &session.messages[k];
            let starts_with_tool_result = first_preserved
                .blocks
                .first()
                .is_some_and(|b| matches!(b, ContentBlock::ToolResult { .. }));
            if !starts_with_tool_result {
                break;
            }
            // Check the message just before the current boundary.
            let preceding = &session.messages[k - 1];
            let preceding_has_tool_use = preceding
                .blocks
                .iter()
                .any(|b| matches!(b, ContentBlock::ToolUse { .. }));
            if preceding_has_tool_use {
                // Pair is intact — walk back one more to include the assistant turn.
                k = k.saturating_sub(1);
                break;
            }
            // Preceding message has no ToolUse but we have a ToolResult —
            // this is already an orphaned pair; walk back to try to fix it.
            k = k.saturating_sub(1);
        }
        k
    };
    let removed = &session.messages[compacted_prefix_len..keep_from];
    let preserved = session.messages[keep_from..].to_vec();
    let summary =
        merge_compact_summaries(existing_summary.as_deref(), &summarize_messages(removed));
    let formatted_summary = format_compact_summary(&summary);
    let continuation = get_compact_continuation_message(&summary, true, !preserved.is_empty());

    let mut compacted_messages = vec![ConversationMessage {
        role: MessageRole::System,
        blocks: vec![ContentBlock::Text { text: continuation }],
        usage: None,
    }];
    compacted_messages.extend(preserved);

    let mut compacted_session = session.clone();
    compacted_session.messages = compacted_messages;
    compacted_session.record_compaction(summary.clone(), removed.len());

    CompactionResult {
        summary,
        formatted_summary,
        compacted_session,
        removed_message_count: removed.len(),
    }
}

fn compacted_summary_prefix_len(session: &Session) -> usize {
    usize::from(
        session
            .messages
            .first()
            .and_then(extract_existing_compacted_summary)
            .is_some(),
    )
}

/// Most recent removed messages listed in a summary's timeline.
const MAX_TIMELINE_ENTRIES: usize = 20;
/// Highlight lines a re-compaction carries forward from the previous summary.
const MAX_CARRIED_HIGHLIGHT_LINES: usize = 40;
/// Characters of a tool result kept in its timeline entry (head and tail).
const TOOL_RESULT_SUMMARY_CHARS: usize = 400;

fn summarize_messages(messages: &[ConversationMessage]) -> String {
    let user_messages = messages
        .iter()
        .filter(|message| message.role == MessageRole::User)
        .count();
    let assistant_messages = messages
        .iter()
        .filter(|message| message.role == MessageRole::Assistant)
        .count();
    let tool_messages = messages
        .iter()
        .filter(|message| message.role == MessageRole::Tool)
        .count();

    let mut tool_names = messages
        .iter()
        .flat_map(|message| message.blocks.iter())
        .filter_map(|block| match block {
            ContentBlock::ToolUse { name, .. } => Some(name.as_str()),
            ContentBlock::ToolResult { tool_name, .. } => Some(tool_name.as_str()),
            ContentBlock::Text { .. } | ContentBlock::Thinking { .. } => None,
        })
        .collect::<Vec<_>>();
    tool_names.sort_unstable();
    tool_names.dedup();

    let mut lines = vec![
        "<summary>".to_string(),
        "Conversation summary:".to_string(),
        format!(
            "- Scope: {} earlier messages compacted (user={}, assistant={}, tool={}).",
            messages.len(),
            user_messages,
            assistant_messages,
            tool_messages
        ),
    ];

    if !tool_names.is_empty() {
        lines.push(format!("- Tools mentioned: {}.", tool_names.join(", ")));
    }

    let recent_user_requests = collect_recent_role_summaries(messages, MessageRole::User, 3);
    if !recent_user_requests.is_empty() {
        lines.push("- Recent user requests:".to_string());
        lines.extend(
            recent_user_requests
                .into_iter()
                .map(|request| format!("  - {request}")),
        );
    }

    let pending_work = infer_pending_work(messages);
    if !pending_work.is_empty() {
        lines.push("- Pending work:".to_string());
        lines.extend(pending_work.into_iter().map(|item| format!("  - {item}")));
    }

    let key_files = collect_key_files(messages);
    if !key_files.is_empty() {
        lines.push(format!("- Key files referenced: {}.", key_files.join(", ")));
    }

    if let Some(current_work) = infer_current_work(messages) {
        lines.push(format!("- Current work: {current_work}"));
    }

    lines.push("- Key timeline:".to_string());
    // Why: one line per removed message made the summary as long as the
    // compaction was large (hundreds of lines after a long tool loop). The
    // newest entries carry the state the model resumes from; older ones
    // are counted, not listed. Bounded with merge_compact_summaries; see
    // `repeated_compaction_keeps_the_summary_bounded`.
    let skipped = messages.len().saturating_sub(MAX_TIMELINE_ENTRIES);
    if skipped > 0 {
        lines.push(format!("  - ({skipped} earlier messages not listed)"));
    }
    for message in &messages[skipped..] {
        let role = match message.role {
            MessageRole::System => "system",
            MessageRole::User => "user",
            MessageRole::Assistant => "assistant",
            MessageRole::Tool => "tool",
        };
        let content = message
            .blocks
            .iter()
            .map(summarize_block)
            .collect::<Vec<_>>()
            .join(" | ");
        lines.push(format!("  - {role}: {content}"));
    }
    lines.push("</summary>".to_string());
    lines.join("\n")
}

fn merge_compact_summaries(existing_summary: Option<&str>, new_summary: &str) -> String {
    let Some(existing_summary) = existing_summary else {
        return new_summary.to_string();
    };

    let mut previous_highlights = extract_summary_highlights(existing_summary);
    // Why: every compaction carries all earlier highlights forward and adds
    // its own, so without a cap the summary grows with each compaction for
    // the life of the session and eventually fills the window it exists to
    // save. Keep the newest lines. Tested by
    // `repeated_compaction_keeps_the_summary_bounded`.
    if previous_highlights.len() > MAX_CARRIED_HIGHLIGHT_LINES {
        let dropped = previous_highlights.len() - MAX_CARRIED_HIGHLIGHT_LINES;
        previous_highlights.drain(..dropped);
        previous_highlights.insert(0, format!("- ({dropped} older summary lines dropped)"));
    }
    let new_formatted_summary = format_compact_summary(new_summary);
    let new_highlights = extract_summary_highlights(&new_formatted_summary);
    let new_timeline = extract_summary_timeline(&new_formatted_summary);

    let mut lines = vec!["<summary>".to_string(), "Conversation summary:".to_string()];

    // Flatten prior highlights directly — do NOT re-nest them under
    // "- Previously compacted context:" or the nesting compounds with each
    // compaction cycle, inflating the summary by ~depth * overhead per turn.
    if !previous_highlights.is_empty() {
        lines.extend(
            previous_highlights
                .into_iter()
                .map(|line| format!("- {line}")),
        );
    }

    if !new_highlights.is_empty() {
        lines.push("- Newly compacted context:".to_string());
        lines.extend(new_highlights.into_iter().map(|line| format!("  {line}")));
    }

    if !new_timeline.is_empty() {
        lines.push("- Key timeline:".to_string());
        lines.extend(new_timeline.into_iter().map(|line| format!("  {line}")));
    }

    lines.push("</summary>".to_string());
    lines.join("\n")
}

fn summarize_block(block: &ContentBlock) -> String {
    let raw = match block {
        ContentBlock::Text { text } => text.clone(),
        ContentBlock::Thinking { thinking, .. } => {
            format!("thinking ({} chars)", thinking.chars().count())
        }
        ContentBlock::ToolUse { name, input, .. } => format!("tool_use {name}({input})"),
        ContentBlock::ToolResult {
            tool_name,
            output,
            is_error,
            ..
        } => {
            // Why: a tool result's finding is often at its end (a test
            // summary, an exit status, the last log line), which a 160-char
            // head cut off. Keep a longer head and the tail. A bash result
            // is first reduced to its readable form (exit status, stdout,
            // stderr; see summarize_bash_output), then bounded the same way,
            // so the status leads and the end of the output survives. Tested
            // by `bash_stub_is_head_and_tail_bounded_and_leads_with_exit_code`.
            let bash = if tool_name == "bash" {
                summarize_bash_output(output)
            } else {
                None
            };
            return format!(
                "tool_result {tool_name}: {}{}",
                if *is_error { "error " } else { "" },
                head_and_tail(bash.as_deref().unwrap_or(output), TOOL_RESULT_SUMMARY_CHARS)
            );
        }
    };
    truncate_summary(&raw, 160)
}

/// The first and last `max_chars / 2` characters of `content`, joined by an
/// ellipsis; `content` itself when it fits.
fn head_and_tail(content: &str, max_chars: usize) -> String {
    match head_tail_parts(content, max_chars) {
        Some((head, tail)) => format!("{head} … {tail}"),
        None => content.to_string(),
    }
}

/// The first and last `max_chars / 2` characters of `content`, or `None`
/// when it is no longer than `max_chars`.
fn head_tail_parts(content: &str, max_chars: usize) -> Option<(&str, &str)> {
    if content.chars().count() <= max_chars {
        return None;
    }
    let half = max_chars / 2;
    Some((char_prefix(content, half), char_suffix(content, half)))
}

/// The first `n` characters of `s` (all of it when shorter).
fn char_prefix(s: &str, n: usize) -> &str {
    s.char_indices().nth(n).map_or(s, |(i, _)| &s[..i])
}

/// The last `n` characters of `s` (all of it when shorter).
fn char_suffix(s: &str, n: usize) -> &str {
    let count = s.chars().count();
    if count <= n {
        return s;
    }
    s.char_indices().nth(count - n).map_or(s, |(i, _)| &s[i..])
}

/// Fewest characters a trimmed tool result keeps, head and tail together.
const MIN_TRIMMED_TOOL_RESULT_CHARS: usize = 2_000;
/// Opens the marker a trimmed tool result carries where its middle was.
const ELISION_OPEN: &str = "\n\n[… ";
/// Follows the elided size in the marker; also how a trimmed result is
/// recognised when it is trimmed again.
const ELISION_PHRASE: &str = " KB of this tool result elided to fit the context window";
const ELISION_CLOSE: &str = " …]\n\n";

/// What [`trim_tool_results`] did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ToolResultTrim {
    /// Tool results cut (or cut further) in this pass.
    pub results_trimmed: usize,
    /// Bytes removed from the history in this pass.
    pub bytes_elided: usize,
    /// Estimated tokens saved, in [`estimate_session_tokens`] units.
    pub tokens_saved: usize,
    /// Index of the earliest message changed.
    pub first_message: Option<usize>,
}

/// Cut oversized tool results to a head and a tail, with a marker the
/// model reads in place of the middle, until about `tokens_to_save`
/// estimated tokens are gone. Only `ToolResult` blocks change.
///
/// Why: compaction summarizes only messages older than its preserved
/// window, and one batch of tool calls is a single assistant message plus
/// its results, all inside that window. Twelve 58 KB `read_file` results
/// went to the server as a 202,643-token request against a 140K limit
/// after compaction had "succeeded" (F42-150). How the cut is chosen:
///
/// - **Largest first, by a common cap.** Every candidate is cut to the
///   same length, the longest that saves enough, so small results stay
///   whole and every large one keeps an equal head and tail. Cutting the
///   oldest whole first would leave the model some files intact and
///   others reduced to 2 KB, with no way to tell which mattered.
/// - **Results the server has not seen first.** Messages at or after
///   `protect_before` were never sent, so cutting them costs no KV-cache
///   reuse; a cut before it invalidates the server's cached prefix from
///   that message on. Already-sent results are cut only when the unsent
///   ones cannot save enough, and then all are capped alike. Pass 0 when
///   the prefix is already rewritten (a compaction this call).
/// - **A floor.** No result is cut below `MIN_TRIMMED_TOOL_RESULT_CHARS`;
///   when even that is not enough, all are cut to the floor and the caller
///   sees fewer tokens saved than asked for.
///
/// The head and tail are at least 1,000 characters each, so a later
/// compaction's 400-character stub of a trimmed result is the same as the
/// full result's (`trimmed_result_compacts_to_the_same_stub`), and a
/// history rebuilt from untrimmed logs summarizes identically.
pub fn trim_tool_results(
    messages: &mut [ConversationMessage],
    tokens_to_save: usize,
    protect_before: usize,
) -> ToolResultTrim {
    if tokens_to_save == 0 {
        return ToolResultTrim::default();
    }
    let all: Vec<(usize, usize)> = messages
        .iter()
        .enumerate()
        .flat_map(|(mi, message)| {
            message
                .blocks
                .iter()
                .enumerate()
                .filter(|(_, block)| {
                    matches!(block, ContentBlock::ToolResult { output, .. }
                        if output.len() > MIN_TRIMMED_TOOL_RESULT_CHARS)
                })
                .map(move |(bi, _)| (mi, bi))
        })
        .collect();
    let unsent: Vec<(usize, usize)> = all
        .iter()
        .copied()
        .filter(|(mi, _)| *mi >= protect_before)
        .collect();

    let mut sets = Vec::new();
    if protect_before > 0 && !unsent.is_empty() && unsent.len() < all.len() {
        sets.push(unsent);
    }
    sets.push(all);
    let last = sets.len() - 1;
    for (i, set) in sets.iter().enumerate() {
        let floor_saving = saving_at(messages, set, MIN_TRIMMED_TOOL_RESULT_CHARS);
        if floor_saving < tokens_to_save && i < last {
            continue;
        }
        let cap = if floor_saving < tokens_to_save {
            MIN_TRIMMED_TOOL_RESULT_CHARS
        } else {
            largest_cap_saving(messages, set, tokens_to_save)
        };
        return apply_cap(messages, set, cap);
    }
    ToolResultTrim::default()
}

/// The largest cap (characters per result) that still saves
/// `tokens_to_save`. `saving_at` only grows as the cap shrinks, and the
/// floor is known to save enough.
fn largest_cap_saving(
    messages: &[ConversationMessage],
    set: &[(usize, usize)],
    tokens_to_save: usize,
) -> usize {
    let longest = set
        .iter()
        .filter_map(|&(mi, bi)| tool_output(&messages[mi].blocks[bi]))
        .map(|output| output.chars().count())
        .max()
        .unwrap_or(MIN_TRIMMED_TOOL_RESULT_CHARS);
    let (mut lo, mut hi) = (
        MIN_TRIMMED_TOOL_RESULT_CHARS,
        longest.max(MIN_TRIMMED_TOOL_RESULT_CHARS),
    );
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if saving_at(messages, set, mid) >= tokens_to_save {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

fn tool_output(block: &ContentBlock) -> Option<&str> {
    match block {
        ContentBlock::ToolResult { output, .. } => Some(output),
        _ => None,
    }
}

fn saving_at(messages: &[ConversationMessage], set: &[(usize, usize)], cap: usize) -> usize {
    set.iter()
        .filter_map(|&(mi, bi)| match &messages[mi].blocks[bi] {
            ContentBlock::ToolResult {
                tool_name, output, ..
            } => trim_tool_output(tool_name, output, cap)
                .map(|(trimmed, _)| output.len() / 4 - trimmed.len() / 4),
            _ => None,
        })
        .sum()
}

fn apply_cap(
    messages: &mut [ConversationMessage],
    set: &[(usize, usize)],
    cap: usize,
) -> ToolResultTrim {
    let mut trim = ToolResultTrim::default();
    for &(mi, bi) in set {
        let ContentBlock::ToolResult {
            tool_name, output, ..
        } = &mut messages[mi].blocks[bi]
        else {
            continue;
        };
        let Some((trimmed, elided)) = trim_tool_output(tool_name, output, cap) else {
            continue;
        };
        trim.results_trimmed += 1;
        trim.bytes_elided += elided;
        trim.tokens_saved += output.len() / 4 - trimmed.len() / 4;
        trim.first_message = Some(trim.first_message.map_or(mi, |m| m.min(mi)));
        *output = trimmed;
    }
    trim
}

/// `output` cut to at most `cap` characters of head and tail around an
/// elision marker, and the bytes this cut removed; `None` when that would
/// not make it shorter. A result trimmed before is cut around its old
/// marker, and the new marker counts both cuts.
fn trim_tool_output(tool_name: &str, output: &str, cap: usize) -> Option<(String, usize)> {
    let half = cap / 2;
    let (head, tail, before_bytes, prior_kb) = match split_elided(output) {
        Some((head_src, prior_kb, tail_src)) => (
            char_prefix(head_src, half),
            char_suffix(tail_src, half),
            head_src.len() + tail_src.len(),
            prior_kb,
        ),
        None => {
            let (head, tail) = head_tail_parts(output, cap)?;
            (head, tail, output.len(), 0)
        }
    };
    let elided = before_bytes - head.len() - tail.len();
    if elided == 0 {
        return None;
    }
    let total_kb = prior_kb + elided.div_ceil(1024);
    let hint = if tool_name == "read_file" {
        "re-read the part you need with read_file offset/limit (line numbers)"
    } else {
        "re-run it narrower if you need the middle"
    };
    let trimmed =
        format!("{head}{ELISION_OPEN}{total_kb}{ELISION_PHRASE}; {hint}{ELISION_CLOSE}{tail}");
    (trimmed.len() < output.len()).then_some((trimmed, elided))
}

/// A trimmed result's head, the KB its marker says were elided, and its
/// tail; `None` for an untrimmed one.
fn split_elided(output: &str) -> Option<(&str, usize, &str)> {
    let phrase = output.find(ELISION_PHRASE)?;
    let open = output[..phrase].rfind(ELISION_OPEN)?;
    let kb = output[open + ELISION_OPEN.len()..phrase].parse().ok()?;
    let close = phrase + output[phrase..].find(ELISION_CLOSE)?;
    Some((&output[..open], kb, &output[close + ELISION_CLOSE.len()..]))
}

/// The readable part of a bash tool result (`BashCommandOutput` JSON) for
/// a compaction stub: exit status first, then stdout, then stderr, line
/// breaks folded to ` / `. The caller bounds it with `head_and_tail`.
/// `None` when `output` is not that JSON, so the caller falls back to the
/// raw text.
///
/// Why: when stdout is empty or short, the head of the raw JSON is mostly
/// keys (`{"stdout":"","stderr":"",…`), and the summary loses whether the
/// command failed and why. Status leads because it is short and is what
/// later turns need most, and the head of a head-and-tail cut keeps it.
/// Old pretty-printed results parse too.
fn summarize_bash_output(output: &str) -> Option<String> {
    let value: serde_json::Value = serde_json::from_str(output).ok()?;
    let field = |key: &str| value.get(key).and_then(serde_json::Value::as_str);
    let fold = |text: &str| {
        text.lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .collect::<Vec<_>>()
            .join(" / ")
    };
    let stdout = fold(field("stdout")?);
    let stderr = fold(field("stderr").unwrap_or(""));
    let mut parts = Vec::new();
    if let Some(status) = field("returnCodeInterpretation") {
        parts.push(format!("[{status}]"));
    }
    if value
        .get("interrupted")
        .and_then(serde_json::Value::as_bool)
        == Some(true)
    {
        parts.push("[interrupted]".to_string());
    }
    if !stdout.is_empty() {
        parts.push(stdout);
    }
    if !stderr.is_empty() {
        parts.push(format!("stderr: {stderr}"));
    }
    if parts.is_empty() {
        parts.push("(no output)".to_string());
    }
    Some(parts.join(" "))
}

fn collect_recent_role_summaries(
    messages: &[ConversationMessage],
    role: MessageRole,
    limit: usize,
) -> Vec<String> {
    messages
        .iter()
        .filter(|message| message.role == role)
        .rev()
        .filter_map(|message| first_text_block(message))
        .take(limit)
        .map(|text| truncate_summary(text, 160))
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect()
}

fn infer_pending_work(messages: &[ConversationMessage]) -> Vec<String> {
    messages
        .iter()
        .rev()
        .filter_map(first_text_block)
        .filter(|text| {
            let lowered = text.to_ascii_lowercase();
            lowered.contains("todo")
                || lowered.contains("next")
                || lowered.contains("pending")
                || lowered.contains("follow up")
                || lowered.contains("remaining")
        })
        .take(3)
        .map(|text| truncate_summary(text, 160))
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect()
}

fn collect_key_files(messages: &[ConversationMessage]) -> Vec<String> {
    let mut files = messages
        .iter()
        .flat_map(|message| message.blocks.iter())
        .map(|block| match block {
            ContentBlock::Text { text } => text.as_str(),
            ContentBlock::ToolUse { input, .. } => input.as_str(),
            ContentBlock::ToolResult { output, .. } => output.as_str(),
            ContentBlock::Thinking { thinking, .. } => thinking.as_str(),
        })
        .flat_map(extract_file_candidates)
        .collect::<Vec<_>>();
    files.sort();
    files.dedup();
    files.into_iter().take(8).collect()
}

fn infer_current_work(messages: &[ConversationMessage]) -> Option<String> {
    messages
        .iter()
        .rev()
        .filter_map(first_text_block)
        .find(|text| !text.trim().is_empty())
        .map(|text| truncate_summary(text, 200))
}

fn first_text_block(message: &ConversationMessage) -> Option<&str> {
    message.blocks.iter().find_map(|block| match block {
        ContentBlock::Text { text } if !text.trim().is_empty() => Some(text.as_str()),
        ContentBlock::ToolUse { .. }
        | ContentBlock::ToolResult { .. }
        | ContentBlock::Thinking { .. }
        | ContentBlock::Text { .. } => None,
    })
}

fn has_interesting_extension(candidate: &str) -> bool {
    std::path::Path::new(candidate)
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            ["rs", "ts", "tsx", "js", "json", "md"]
                .iter()
                .any(|expected| extension.eq_ignore_ascii_case(expected))
        })
}

fn extract_file_candidates(content: &str) -> Vec<String> {
    content
        .split_whitespace()
        .filter_map(|token| {
            let candidate = token.trim_matches(|char: char| {
                matches!(char, ',' | '.' | ':' | ';' | ')' | '(' | '"' | '\'' | '`')
            });
            if candidate.contains('/') && has_interesting_extension(candidate) {
                Some(candidate.to_string())
            } else {
                None
            }
        })
        .collect()
}

fn truncate_summary(content: &str, max_chars: usize) -> String {
    if content.chars().count() <= max_chars {
        return content.to_string();
    }
    let mut truncated = content.chars().take(max_chars).collect::<String>();
    truncated.push('…');
    truncated
}

fn estimate_message_tokens(message: &ConversationMessage) -> usize {
    message
        .blocks
        .iter()
        .map(|block| match block {
            ContentBlock::Text { text } => text.len() / 4 + 1,
            ContentBlock::ToolUse { name, input, .. } => (name.len() + input.len()) / 4 + 1,
            ContentBlock::ToolResult {
                tool_name, output, ..
            } => (tool_name.len() + output.len()) / 4 + 1,
            ContentBlock::Thinking {
                thinking,
                signature,
            } => thinking.len() / 4 + signature.as_ref().map_or(0, |value| value.len() / 4 + 1),
        })
        .sum()
}

fn extract_tag_block(content: &str, tag: &str) -> Option<String> {
    let start = format!("<{tag}>");
    let end = format!("</{tag}>");
    let start_index = content.find(&start)? + start.len();
    let end_index = content[start_index..].find(&end)? + start_index;
    Some(content[start_index..end_index].to_string())
}

fn strip_tag_block(content: &str, tag: &str) -> String {
    let start = format!("<{tag}>");
    let end = format!("</{tag}>");
    if let (Some(start_index), Some(end_index_rel)) = (content.find(&start), content.find(&end)) {
        let end_index = end_index_rel + end.len();
        let mut stripped = String::new();
        stripped.push_str(&content[..start_index]);
        stripped.push_str(&content[end_index..]);
        stripped
    } else {
        content.to_string()
    }
}

fn collapse_blank_lines(content: &str) -> String {
    let mut result = String::new();
    let mut last_blank = false;
    for line in content.lines() {
        let is_blank = line.trim().is_empty();
        if is_blank && last_blank {
            continue;
        }
        result.push_str(line);
        result.push('\n');
        last_blank = is_blank;
    }
    result
}

fn extract_existing_compacted_summary(message: &ConversationMessage) -> Option<String> {
    if message.role != MessageRole::System {
        return None;
    }

    let text = first_text_block(message)?;
    let summary = text.strip_prefix(COMPACT_CONTINUATION_PREAMBLE)?;
    let summary = summary
        .split_once(&format!("\n\n{COMPACT_RECENT_MESSAGES_NOTE}"))
        .map_or(summary, |(value, _)| value);
    let summary = [
        COMPACT_DIRECT_RESUME_INSTRUCTION,
        COMPACT_DIRECT_RESUME_INSTRUCTION_V1,
    ]
    .iter()
    .find_map(|instruction| summary.split_once(&format!("\n{instruction}")))
    .map_or(summary, |(value, _)| value);
    Some(summary.trim().to_string())
}

fn extract_summary_highlights(summary: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let mut in_timeline = false;

    for line in format_compact_summary(summary).lines() {
        let trimmed = line.trim_end();
        if trimmed.is_empty() || trimmed == "Summary:" || trimmed == "Conversation summary:" {
            continue;
        }
        if trimmed == "- Key timeline:" {
            in_timeline = true;
            continue;
        }
        if in_timeline {
            continue;
        }
        lines.push(trimmed.to_string());
    }

    lines
}

fn extract_summary_timeline(summary: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let mut in_timeline = false;

    for line in format_compact_summary(summary).lines() {
        let trimmed = line.trim_end();
        if trimmed == "- Key timeline:" {
            in_timeline = true;
            continue;
        }
        if !in_timeline {
            continue;
        }
        if trimmed.is_empty() {
            break;
        }
        lines.push(trimmed.to_string());
    }

    lines
}

#[cfg(test)]
mod tests {
    use super::{
        collect_key_files, compact_session, extract_existing_compacted_summary,
        format_compact_summary, get_compact_continuation_message, infer_pending_work,
        should_compact, CompactionConfig, COMPACT_CONTINUATION_PREAMBLE,
        COMPACT_DIRECT_RESUME_INSTRUCTION, COMPACT_DIRECT_RESUME_INSTRUCTION_V1,
    };
    use crate::session::{ContentBlock, ConversationMessage, MessageRole, Session};

    #[test]
    fn formats_compact_summary_like_upstream() {
        let summary = "<analysis>scratch</analysis>\n<summary>Kept work</summary>";
        assert_eq!(format_compact_summary(summary), "Summary:\nKept work");
    }

    #[test]
    fn leaves_small_sessions_unchanged() {
        let mut session = Session::new();
        session.messages = vec![ConversationMessage::user_text("hello")];

        let result = compact_session(&session, CompactionConfig::default());
        assert_eq!(result.removed_message_count, 0);
        assert_eq!(result.compacted_session, session);
        assert!(result.summary.is_empty());
        assert!(result.formatted_summary.is_empty());
    }

    #[test]
    fn compacts_older_messages_into_a_system_summary() {
        let mut session = Session::new();
        session.messages = vec![
            ConversationMessage::user_text("one ".repeat(200)),
            ConversationMessage::assistant(vec![ContentBlock::Text {
                text: "two ".repeat(200),
            }]),
            ConversationMessage::tool_result("1", "bash", "ok ".repeat(200), false),
            ConversationMessage {
                role: MessageRole::Assistant,
                blocks: vec![ContentBlock::Text {
                    text: "recent".to_string(),
                }],
                usage: None,
            },
        ];

        let result = compact_session(
            &session,
            CompactionConfig {
                preserve_recent_messages: 2,
                max_estimated_tokens: 1,
            },
        );

        // With the tool-use/tool-result boundary fix, the compaction preserves
        // one extra message to avoid an orphaned tool result at the boundary.
        // messages[1] (assistant) must be kept along with messages[2] (tool result).
        assert!(
            result.removed_message_count <= 2,
            "expected at most 2 removed, got {}",
            result.removed_message_count
        );
        assert_eq!(
            result.compacted_session.messages[0].role,
            MessageRole::System
        );
        assert!(matches!(
            &result.compacted_session.messages[0].blocks[0],
            ContentBlock::Text { text } if text.contains("Summary:")
        ));
        assert!(result.formatted_summary.contains("Scope:"));
        assert!(result.formatted_summary.contains("Key timeline:"));
        assert!(should_compact(
            &session,
            CompactionConfig {
                preserve_recent_messages: 2,
                max_estimated_tokens: 1,
            }
        ));
        // Note: with the tool-use/tool-result boundary guard the compacted session
        // may preserve one extra message at the boundary, so token reduction is
        // not guaranteed for small sessions. The invariant that matters is that
        // the removed_message_count is non-zero (something was compacted).
        assert!(
            result.removed_message_count > 0,
            "compaction must remove at least one message"
        );
    }

    #[test]
    fn keeps_previous_compacted_context_when_compacting_again() {
        let mut initial_session = Session::new();
        initial_session.messages = vec![
            ConversationMessage::user_text("Investigate rust/crates/runtime/src/compact.rs"),
            ConversationMessage::assistant(vec![ContentBlock::Text {
                text: "I will inspect the compact flow.".to_string(),
            }]),
            ConversationMessage::user_text("Also update rust/crates/runtime/src/conversation.rs"),
            ConversationMessage::assistant(vec![ContentBlock::Text {
                text: "Next: preserve prior summary context during auto compact.".to_string(),
            }]),
        ];
        let config = CompactionConfig {
            preserve_recent_messages: 2,
            max_estimated_tokens: 1,
        };

        let first = compact_session(&initial_session, config);
        let mut follow_up_messages = first.compacted_session.messages.clone();
        follow_up_messages.extend([
            ConversationMessage::user_text("Please add regression tests for compaction."),
            ConversationMessage::assistant(vec![ContentBlock::Text {
                text: "Working on regression coverage now.".to_string(),
            }]),
        ]);

        let mut second_session = Session::new();
        second_session.messages = follow_up_messages;
        let second = compact_session(&second_session, config);

        // Prior highlights are flattened into the top-level list rather than
        // re-nested under a "Previously compacted context:" header, so repeated
        // compactions do not compound nesting depth.
        assert!(!second
            .formatted_summary
            .contains("Previously compacted context:"));
        assert!(second
            .formatted_summary
            .contains("Scope: 2 earlier messages compacted"));
        assert!(second
            .formatted_summary
            .contains("Newly compacted context:"));
        assert!(second
            .formatted_summary
            .contains("Also update rust/crates/runtime/src/conversation.rs"));
        assert!(matches!(
            &second.compacted_session.messages[0].blocks[0],
            ContentBlock::Text { text }
                if !text.contains("Previously compacted context:")
                    && text.contains("Newly compacted context:")
        ));
        assert!(matches!(
            &second.compacted_session.messages[1].blocks[0],
            ContentBlock::Text { text } if text.contains("Please add regression tests for compaction.")
        ));
    }

    #[test]
    fn parses_summaries_written_with_either_resume_instruction() {
        // A summary with no preserved tail ends on the instruction itself;
        // one written before the wording changed must still parse clean.
        for instruction in [
            COMPACT_DIRECT_RESUME_INSTRUCTION,
            COMPACT_DIRECT_RESUME_INSTRUCTION_V1,
        ] {
            let text = format!(
                "{COMPACT_CONTINUATION_PREAMBLE}Summary:\n- Scope: 3 earlier messages compacted.\n{instruction}"
            );
            let message = ConversationMessage {
                role: MessageRole::System,
                blocks: vec![ContentBlock::Text { text }],
                usage: None,
            };
            assert_eq!(
                extract_existing_compacted_summary(&message).as_deref(),
                Some("Summary:\n- Scope: 3 earlier messages compacted.")
            );
        }
        let fresh = get_compact_continuation_message("<summary>x</summary>", true, false);
        assert!(!fresh.contains("do not recap"));
    }

    #[test]
    fn ignores_existing_compacted_summary_when_deciding_to_recompact() {
        let summary = "<summary>Conversation summary:\n- Scope: earlier work preserved.\n- Key timeline:\n  - user: large preserved context\n</summary>";
        let mut session = Session::new();
        session.messages = vec![
            ConversationMessage {
                role: MessageRole::System,
                blocks: vec![ContentBlock::Text {
                    text: get_compact_continuation_message(summary, true, true),
                }],
                usage: None,
            },
            ConversationMessage::user_text("tiny"),
            ConversationMessage::assistant(vec![ContentBlock::Text {
                text: "recent".to_string(),
            }]),
        ];

        assert!(!should_compact(
            &session,
            CompactionConfig {
                preserve_recent_messages: 2,
                max_estimated_tokens: 1,
            }
        ));
    }

    #[test]
    fn truncates_long_blocks_in_summary() {
        let summary = super::summarize_block(&ContentBlock::Text {
            text: "x".repeat(400),
        });
        assert!(summary.ends_with('…'));
        assert!(summary.chars().count() <= 161);
    }

    /// F42-118: thirty compactions of a long tool loop must not grow the
    /// summary without limit (carried highlights and the timeline are both
    /// capped), and it must stop growing once the caps are reached.
    #[test]
    fn repeated_compaction_keeps_the_summary_bounded() {
        let config = CompactionConfig {
            preserve_recent_messages: 4,
            max_estimated_tokens: 0,
        };
        let mut session = Session::new();
        let mut lengths = Vec::new();
        for round in 0..30 {
            for step in 0..40 {
                session
                    .messages
                    .push(ConversationMessage::user_text(format!(
                        "round {round} step {step}: next look at src/file{step}.rs {}",
                        "detail ".repeat(40)
                    )));
                session.messages.push(ConversationMessage::tool_result(
                    format!("t{round}-{step}"),
                    "bash",
                    "output ".repeat(300),
                    false,
                ));
            }
            let result = compact_session(&session, config);
            assert!(result.removed_message_count > 0);
            lengths.push(result.summary.len());
            session = result.compacted_session;
        }
        let max = *lengths.iter().max().expect("30 rounds");
        assert!(max < 24_000, "summary reached {max} chars: {lengths:?}");
        assert!(
            lengths[29] <= lengths[9] + 2_000,
            "summary still growing after the caps engaged: {lengths:?}"
        );
    }

    #[test]
    fn tool_result_summary_keeps_the_tail_of_long_output() {
        let block = ContentBlock::ToolResult {
            tool_use_id: "t1".to_string(),
            tool_name: "bash".to_string(),
            output: format!("{}\ntest result: ok. 42 passed", "compiling ".repeat(200)),
            is_error: false,
        };
        let summary = super::summarize_block(&block);
        assert!(summary.ends_with("test result: ok. 42 passed"), "{summary}");
        assert!(summary.starts_with("tool_result bash: compiling"));
        assert!(summary.chars().count() < 450);
    }

    fn bash_stub(output: &str) -> String {
        super::summarize_block(&ContentBlock::ToolResult {
            tool_use_id: "t".into(),
            tool_name: "bash".into(),
            output: output.into(),
            is_error: false,
        })
    }

    #[test]
    fn bash_stub_shows_status_and_output_not_json_keys() {
        assert_eq!(
            bash_stub(
                r#"{"stdout":"","stderr":"","interrupted":false,"noOutputExpected":true,"sandbox":"HOME=./.sandbox-home TMPDIR=./.sandbox-tmp"}"#
            ),
            "tool_result bash: (no output)"
        );
        assert_eq!(
            bash_stub(
                r#"{"stdout":"","stderr":"oops: not found\n","interrupted":false,"returnCodeInterpretation":"exit_code:7"}"#
            ),
            "tool_result bash: [exit_code:7] stderr: oops: not found"
        );
        assert_eq!(
            bash_stub(r#"{"stdout":"a\nb\n","stderr":"","interrupted":false}"#),
            "tool_result bash: a / b"
        );
        // Results stored before the compact format are pretty JSON.
        assert_eq!(
            bash_stub("{\n  \"stdout\": \"hi\\n\",\n  \"stderr\": \"\",\n  \"rawOutputPath\": null,\n  \"interrupted\": false\n}"),
            "tool_result bash: hi"
        );
        // Not bash JSON (a capped or error string): raw text, as before.
        assert_eq!(bash_stub("not json"), "tool_result bash: not json");
    }

    /// F42-117 + F42-118: a long bash result is reduced to its readable
    /// form and then cut to head and tail, so the stub starts with the exit
    /// status and still ends with the last stderr line.
    #[test]
    fn bash_stub_is_head_and_tail_bounded_and_leads_with_exit_code() {
        let stdout = (0..500)
            .map(|line| format!("compiling crate{line}"))
            .collect::<Vec<_>>()
            .join("\n");
        let output = serde_json::json!({
            "stdout": stdout,
            "stderr": "error[E0308]: mismatched types\nerror: could not compile `runtime`",
            "interrupted": false,
            "returnCodeInterpretation": "exit_code:101",
        })
        .to_string();
        assert!(output.len() > 5_000);
        let stub = bash_stub(&output);
        assert!(
            stub.starts_with("tool_result bash: [exit_code:101] compiling crate0 / "),
            "{stub}"
        );
        assert!(stub.contains(" … "), "{stub}");
        assert!(
            stub.ends_with(
                "stderr: error[E0308]: mismatched types / error: could not compile `runtime`"
            ),
            "{stub}"
        );
        assert!(!stub.contains("\"stdout\""), "{stub}");
        let prefix = "tool_result bash: ".chars().count();
        assert!(
            stub.chars().count()
                <= prefix + super::TOOL_RESULT_SUMMARY_CHARS + " … ".chars().count(),
            "{} chars: {stub}",
            stub.chars().count()
        );
    }

    #[test]
    fn extracts_key_files_from_message_content() {
        let files = collect_key_files(&[ConversationMessage::user_text(
            "Update rust/crates/runtime/src/compact.rs and rust/crates/rusty-claude-cli/src/main.rs next.",
        )]);
        assert!(files.contains(&"rust/crates/runtime/src/compact.rs".to_string()));
        assert!(files.contains(&"rust/crates/rusty-claude-cli/src/main.rs".to_string()));
    }

    /// Regression: compaction must not split an assistant(ToolUse) /
    /// user(ToolResult) pair at the boundary. An orphaned tool-result message
    /// without the preceding assistant `tool_calls` causes a 400 on the
    /// OpenAI-compat path (gaebal-gajae repro 2026-04-09).
    #[test]
    fn compaction_does_not_split_tool_use_tool_result_pair() {
        use crate::session::{ContentBlock, Session};

        let tool_id = "call_abc";
        let mut session = Session::default();
        // Turn 1: user prompt
        session
            .push_message(ConversationMessage::user_text("Search for files"))
            .unwrap();
        // Turn 2: assistant calls a tool
        session
            .push_message(ConversationMessage::assistant(vec![
                ContentBlock::ToolUse {
                    id: tool_id.to_string(),
                    name: "search".to_string(),
                    input: "{\"q\":\"*.rs\"}".to_string(),
                },
            ]))
            .unwrap();
        // Turn 3: tool result
        session
            .push_message(ConversationMessage::tool_result(
                tool_id,
                "search",
                "found 5 files",
                false,
            ))
            .unwrap();
        // Turn 4: assistant final response
        session
            .push_message(ConversationMessage::assistant(vec![ContentBlock::Text {
                text: "Done.".to_string(),
            }]))
            .unwrap();

        // Compact preserving only 1 recent message — without the fix this
        // would cut the boundary so that the tool result (turn 3) is first,
        // without its preceding assistant tool_calls (turn 2).
        let config = CompactionConfig {
            preserve_recent_messages: 1,
            ..CompactionConfig::default()
        };
        let result = compact_session(&session, config);
        // After compaction, no two consecutive messages should have the pattern
        // tool_result immediately following a non-assistant message (i.e. an
        // orphaned tool result without a preceding assistant ToolUse).
        let messages = &result.compacted_session.messages;
        for i in 1..messages.len() {
            let curr_is_tool_result = messages[i]
                .blocks
                .first()
                .is_some_and(|b| matches!(b, ContentBlock::ToolResult { .. }));
            if curr_is_tool_result {
                let prev_has_tool_use = messages[i - 1]
                    .blocks
                    .iter()
                    .any(|b| matches!(b, ContentBlock::ToolUse { .. }));
                assert!(
                    prev_has_tool_use,
                    "message[{}] is a ToolResult but message[{}] has no ToolUse: {:?}",
                    i,
                    i - 1,
                    messages[i - 1].blocks
                );
            }
        }
    }

    #[test]
    fn infers_pending_work_from_recent_messages() {
        let pending = infer_pending_work(&[
            ConversationMessage::user_text("done"),
            ConversationMessage::assistant(vec![ContentBlock::Text {
                text: "Next: update tests and follow up on remaining CLI polish.".to_string(),
            }]),
        ]);
        assert_eq!(pending.len(), 1);
        assert!(pending[0].contains("Next: update tests"));
    }

    fn result_message(id: &str, tool: &str, output: String) -> ConversationMessage {
        ConversationMessage::tool_result(id, tool, output, false)
    }

    /// A tool output whose head and tail name it, so a test can tell which
    /// survived a cut.
    fn tagged_output(tag: &str, bytes: usize) -> String {
        let head = format!("HEAD-{tag} ");
        let tail = format!(" TAIL-{tag}");
        format!(
            "{head}{}{tail}",
            "x".repeat(bytes - head.len() - tail.len())
        )
    }

    fn output_of(message: &ConversationMessage) -> &str {
        match &message.blocks[0] {
            ContentBlock::ToolResult { output, .. } => output,
            other => panic!("not a tool result: {other:?}"),
        }
    }

    #[test]
    fn trims_large_results_to_a_common_cap_and_leaves_small_ones() {
        let mut messages = vec![
            result_message("a", "read_file", tagged_output("a", 60_000)),
            result_message("b", "read_file", tagged_output("b", 40_000)),
            result_message("c", "read_file", tagged_output("c", 1_500)),
        ];
        let small = output_of(&messages[2]).to_string();
        let trim = super::trim_tool_results(&mut messages, 15_000, 0);

        assert!(trim.tokens_saved >= 15_000, "{trim:?}");
        assert_eq!(
            output_of(&messages[2]),
            small,
            "a small result must stay whole"
        );
        let (a, b) = (output_of(&messages[0]), output_of(&messages[1]));
        for (out, tag) in [(a, "a"), (b, "b")] {
            assert!(out.starts_with(&format!("HEAD-{tag} ")), "head kept");
            assert!(out.ends_with(&format!(" TAIL-{tag}")), "tail kept");
            assert!(out.contains("KB of this tool result elided to fit the context window"));
            assert!(
                out.contains("read_file offset/limit"),
                "read_file hint: {out:.80}"
            );
        }
        // One cap for every cut result: the same head and tail lengths, so
        // the lengths differ only by the marker's KB figure.
        assert!(a.len().abs_diff(b.len()) < 8, "{} vs {}", a.len(), b.len());
        assert_eq!(trim.results_trimmed, 2);
        assert_eq!(trim.first_message, Some(0));
    }

    #[test]
    fn trims_results_the_server_has_not_seen_before_sent_ones() {
        let mut messages = vec![
            result_message("old", "read_file", tagged_output("old", 50_000)),
            result_message("new1", "read_file", tagged_output("new1", 50_000)),
            result_message("new2", "read_file", tagged_output("new2", 50_000)),
        ];
        let old = output_of(&messages[0]).to_string();
        // Enough to save from the two unsent results alone.
        let trim = super::trim_tool_results(&mut messages, 10_000, 1);
        assert_eq!(
            output_of(&messages[0]),
            old,
            "the sent result must not be cut"
        );
        assert_eq!(trim.first_message, Some(1));
        assert!(trim.tokens_saved >= 10_000);

        // More than the unsent ones can give: every result is capped alike.
        let mut messages = vec![
            result_message("old", "read_file", tagged_output("old", 50_000)),
            result_message("new", "read_file", tagged_output("new", 50_000)),
        ];
        let trim = super::trim_tool_results(&mut messages, 18_000, 1);
        assert_eq!(trim.results_trimmed, 2);
        assert_eq!(trim.first_message, Some(0));
        assert!(trim.tokens_saved >= 18_000);
    }

    #[test]
    fn trimming_again_cuts_around_the_old_marker_and_counts_both_cuts() {
        let mut messages = vec![result_message("a", "bash", tagged_output("a", 64_000))];
        super::trim_tool_results(&mut messages, 6_000, 0);
        let once = output_of(&messages[0]).to_string();
        super::trim_tool_results(&mut messages, 6_000, 0);
        let twice = output_of(&messages[0]);
        assert!(twice.len() < once.len());
        assert_eq!(twice.matches("elided to fit the context window").count(), 1);
        assert!(twice.starts_with("HEAD-a ") && twice.ends_with(" TAIL-a"));
        assert!(twice.contains("re-run it narrower"), "non-read_file hint");
        let kb: usize = twice
            .split("[… ")
            .nth(1)
            .and_then(|rest| rest.split(' ').next())
            .and_then(|n| n.parse().ok())
            .expect("marker KB");
        assert!(kb >= 47, "the marker must count both cuts, said {kb} KB");
    }

    #[test]
    fn trimming_stops_at_the_floor_when_it_cannot_save_enough() {
        let mut messages = vec![
            result_message("a", "read_file", tagged_output("a", 10_000)),
            result_message("b", "read_file", tagged_output("b", 10_000)),
        ];
        let trim = super::trim_tool_results(&mut messages, 1_000_000, 0);
        assert_eq!(trim.results_trimmed, 2);
        assert!(trim.tokens_saved < 1_000_000);
        for message in &messages {
            let out = output_of(message);
            let kept = out.chars().count() - out.split("\n\n").nth(1).unwrap().chars().count();
            assert!(
                kept >= super::MIN_TRIMMED_TOOL_RESULT_CHARS - 8,
                "kept {kept}"
            );
        }
    }

    /// A later compaction stubs a trimmed result exactly as it stubs the
    /// full one, so a history rebuilt from cherryd's untrimmed log
    /// summarizes the same as the live one did.
    #[test]
    fn trimmed_result_compacts_to_the_same_stub() {
        let full = format!("{}{}", "a".repeat(30_000), "z".repeat(30_000));
        let mut messages = vec![result_message("a", "read_file", full.clone())];
        super::trim_tool_results(&mut messages, 12_000, 0);
        assert_ne!(output_of(&messages[0]), full);
        let stub = |output: &str| {
            super::summarize_block(&ContentBlock::ToolResult {
                tool_use_id: "a".into(),
                tool_name: "read_file".into(),
                output: output.to_string(),
                is_error: false,
            })
        };
        assert_eq!(stub(output_of(&messages[0])), stub(&full));
    }
}
