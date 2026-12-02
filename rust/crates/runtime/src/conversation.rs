use std::collections::BTreeMap;
use std::fmt::{Display, Formatter};
use std::path::PathBuf;

use serde_json::{Map, Value};
use telemetry::SessionTracer;

use crate::compact::{
    compact_session, estimate_messages_tokens, estimate_session_tokens,
    estimate_system_prompt_tokens, trim_tool_results, CompactionConfig, CompactionResult,
    ToolResultTrim,
};
use crate::config::RuntimeFeatureConfig;
use crate::hooks::{HookAbortSignal, HookProgressReporter, HookRunResult, HookRunner};
use crate::permissions::{
    PermissionContext, PermissionOutcome, PermissionPolicy, PermissionPrompter,
};
use crate::session::{ContentBlock, ConversationMessage, Session};
use crate::usage::{TokenUsage, UsageTracker};

const DEFAULT_AUTO_COMPACTION_INPUT_TOKENS_THRESHOLD: u32 = 100_000;
const AUTO_COMPACTION_THRESHOLD_ENV_VAR: &str = "CLAUDE_CODE_AUTO_COMPACT_INPUT_TOKENS";
/// Where a context fit aims the request, as a share of the auto-compaction
/// threshold, when compaction alone leaves it above that share.
///
/// Why: the projection is a chars/4 estimate that leaves out the system
/// prompt and tool schemas, and code tokenizes denser than 4 bytes a token
/// (F42-150: ~175K estimated was 202,643 real on Qwen3.8). Landing at 70%
/// leaves room for that error plus the model's reply, and is the same share
/// cherryd's overflow recovery retunes the threshold to. Tested by
/// `trims_a_batch_of_tool_results_compaction_cannot_reach`.
const CONTEXT_FIT_TARGET_PERCENT: u64 = 70;

/// Fully assembled request payload sent to the upstream model client.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiRequest {
    pub system_prompt: Vec<String>,
    pub messages: Vec<ConversationMessage>,
}

/// Streamed events emitted while processing a single assistant turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AssistantEvent {
    Thinking {
        thinking: String,
        signature: Option<String>,
    },
    TextDelta(String),
    ToolUse {
        id: String,
        name: String,
        input: String,
    },
    Usage(TokenUsage),
    PromptCache(PromptCacheEvent),
    MessageStop,
}

/// Prompt-cache telemetry captured from the provider response stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptCacheEvent {
    pub unexpected: bool,
    pub reason: String,
    pub previous_cache_read_input_tokens: u32,
    pub current_cache_read_input_tokens: u32,
    pub token_drop: u32,
}

/// Minimal streaming API contract required by [`ConversationRuntime`].
pub trait ApiClient {
    fn stream(&mut self, request: ApiRequest) -> Result<Vec<AssistantEvent>, RuntimeError>;
}

/// Trait implemented by tool dispatchers that execute model-requested tools.
pub trait ToolExecutor {
    fn execute(&mut self, tool_name: &str, input: &str) -> Result<String, ToolError>;
}

/// Error returned when a tool invocation fails locally.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolError {
    message: String,
}

impl ToolError {
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl Display for ToolError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for ToolError {}

/// Error returned when a conversation turn cannot be completed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeError {
    message: String,
}

impl RuntimeError {
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl Display for RuntimeError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for RuntimeError {}

/// Summary of one completed runtime turn, including tool results and usage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnSummary {
    pub assistant_messages: Vec<ConversationMessage>,
    pub tool_results: Vec<ConversationMessage>,
    pub prompt_cache_events: Vec<PromptCacheEvent>,
    pub iterations: usize,
    pub usage: TokenUsage,
    pub auto_compaction: Option<AutoCompactionEvent>,
}

/// Details about automatic session compaction applied during a turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AutoCompactionEvent {
    pub removed_message_count: usize,
}

/// What one context fit did to the history before a model call: the
/// compaction, the tool results trimmed after it, and the projected size
/// either side. Sizes are in projection units (the last reported prompt
/// plus a chars/4 estimate of what was appended since; see
/// `projected_context_tokens`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextFit {
    pub tokens_before: u64,
    pub tokens_after: u64,
    /// The auto-compaction threshold the fit ran against.
    pub limit_tokens: u64,
    pub removed_message_count: usize,
    pub tool_results_trimmed: usize,
    pub bytes_elided: usize,
}

impl ContextFit {
    /// The projected request is under the limit.
    #[must_use]
    pub fn fits(&self) -> bool {
        self.tokens_after < self.limit_tokens
    }
}

/// Coordinates the model loop, tool execution, hooks, and session updates.
pub struct ConversationRuntime<C, T> {
    session: Session,
    api_client: C,
    tool_executor: T,
    permission_policy: PermissionPolicy,
    system_prompt: Vec<String>,
    max_iterations: usize,
    usage_tracker: UsageTracker,
    hook_runner: HookRunner,
    auto_compaction_input_tokens_threshold: u32,
    hook_abort_signal: HookAbortSignal,
    hook_progress_reporter: Option<Box<dyn HookProgressReporter>>,
    session_tracer: Option<SessionTracer>,
    /// Armed when the context is compacted, disarmed by the probe that
    /// consumes it. `session.compaction` cannot serve this role: it is
    /// sticky (set once in `record_compaction`, persisted, restored on
    /// load), so gating on it re-probes on every later turn forever.
    health_probe_pending: bool,
    /// Directory the post-compaction canary globs. `None` falls back to
    /// the process cwd, which for a daemon embedder is whatever it was
    /// launched with — see `with_health_probe_root`.
    health_probe_root: Option<PathBuf>,
    /// Whether the post-compaction canary runs at all. An embedder that
    /// owns its own tool executor can turn it off: the probe is a real tool
    /// call, so it reaches whatever that executor does around each call.
    health_probe_enabled: bool,
    /// What the most recent model call reported as its prompt size, and the
    /// session shape it was measured against. `None` until a call reports
    /// usage, and after anything rewrites the history (compaction).
    context_baseline: Option<ContextBaseline>,
    /// Told about every automatic context fit, before the call it was for.
    context_fit_reporter: Option<Box<dyn FnMut(&ContextFit)>>,
    /// Estimated size of the tool schemas the embedder's client sends with
    /// every request. The runtime never sees them (`ApiRequest` carries the
    /// system prompt and messages only), so the embedder supplies it.
    tool_schema_tokens: u64,
}

/// The prompt size the provider reported for one request, keyed to the
/// session it was measured on, so the auto-compaction trigger can add an
/// estimate of only what has been appended since.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ContextBaseline {
    prompt_tokens: u64,
    /// `session.messages.len()` when the request was built.
    message_count: usize,
    /// `session.compaction.count` at the same moment; a differing count
    /// means the history was rewritten under this baseline.
    compaction_count: u32,
}

impl<C, T> ConversationRuntime<C, T>
where
    C: ApiClient,
    T: ToolExecutor,
{
    #[must_use]
    pub fn new(
        session: Session,
        api_client: C,
        tool_executor: T,
        permission_policy: PermissionPolicy,
        system_prompt: Vec<String>,
    ) -> Self {
        Self::new_with_features(
            session,
            api_client,
            tool_executor,
            permission_policy,
            system_prompt,
            &RuntimeFeatureConfig::default(),
        )
    }

    #[must_use]
    #[allow(clippy::needless_pass_by_value)]
    pub fn new_with_features(
        session: Session,
        api_client: C,
        tool_executor: T,
        permission_policy: PermissionPolicy,
        system_prompt: Vec<String>,
        feature_config: &RuntimeFeatureConfig,
    ) -> Self {
        let usage_tracker = UsageTracker::from_session(&session);
        // A session rehydrated from disk that carries compaction metadata
        // has not been probed in this process yet, so arm it once.
        let health_probe_pending = session.compaction.is_some();
        Self {
            session,
            api_client,
            tool_executor,
            permission_policy,
            system_prompt,
            max_iterations: usize::MAX,
            usage_tracker,
            hook_runner: HookRunner::from_feature_config(feature_config),
            auto_compaction_input_tokens_threshold: auto_compaction_threshold_from_env(),
            hook_abort_signal: HookAbortSignal::default(),
            hook_progress_reporter: None,
            session_tracer: None,
            health_probe_pending,
            health_probe_root: None,
            health_probe_enabled: true,
            context_baseline: None,
            context_fit_reporter: None,
            tool_schema_tokens: 0,
        }
    }

    /// Call `reporter` with every automatic context fit (compaction, tool
    /// results trimmed, or both), right before the model call it made room
    /// for. An embedder uses it to report the numbers; nothing in it can
    /// change the fit.
    #[must_use]
    pub fn with_context_fit_reporter(
        mut self,
        reporter: impl FnMut(&ContextFit) + 'static,
    ) -> Self {
        self.context_fit_reporter = Some(Box::new(reporter));
        self
    }

    /// Turn the post-compaction health canary on or off (on by default).
    /// The canary checks that the tool executor still answers by running a
    /// real `glob_search` through it, so an embedder whose executor
    /// persists, broadcasts or locks around every call sees a phantom tool
    /// call. Such an embedder checks its own health and turns this off.
    #[must_use]
    pub fn with_session_health_probe(mut self, enabled: bool) -> Self {
        self.health_probe_enabled = enabled;
        self
    }

    /// Bound the post-compaction health canary to a specific directory.
    /// Without this the probe globs the process cwd; a daemon embedder
    /// whose cwd is `$HOME` (or `/`) would walk the entire tree.
    #[must_use]
    pub fn with_health_probe_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.health_probe_root = Some(root.into());
        self
    }

    #[must_use]
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    #[must_use]
    pub fn with_auto_compaction_input_tokens_threshold(mut self, threshold: u32) -> Self {
        self.auto_compaction_input_tokens_threshold = threshold;
        self
    }

    /// Tell the runtime how many tokens the tool schemas add to every
    /// request (see [`Self::estimated_context_tokens`]); 0 by default.
    #[must_use]
    pub fn with_tool_schema_tokens(mut self, tokens: u64) -> Self {
        self.tool_schema_tokens = tokens;
        self
    }

    /// Adjust the auto-compaction threshold on a live runtime. The
    /// builder above only works at construction; embedders that expose
    /// runtime-tunable session options (cherryd's `/options
    /// context_limit_tokens`) need to change it between turns.
    pub fn set_auto_compaction_input_tokens_threshold(&mut self, threshold: u32) {
        self.auto_compaction_input_tokens_threshold = threshold;
    }

    #[must_use]
    pub fn with_hook_abort_signal(mut self, hook_abort_signal: HookAbortSignal) -> Self {
        self.hook_abort_signal = hook_abort_signal;
        self
    }

    #[must_use]
    pub fn with_hook_progress_reporter(
        mut self,
        hook_progress_reporter: Box<dyn HookProgressReporter>,
    ) -> Self {
        self.hook_progress_reporter = Some(hook_progress_reporter);
        self
    }

    #[must_use]
    pub fn with_session_tracer(mut self, session_tracer: SessionTracer) -> Self {
        self.session_tracer = Some(session_tracer);
        self
    }

    fn run_pre_tool_use_hook(&mut self, tool_name: &str, input: &str) -> HookRunResult {
        if let Some(reporter) = self.hook_progress_reporter.as_mut() {
            self.hook_runner.run_pre_tool_use_with_context(
                tool_name,
                input,
                Some(&self.hook_abort_signal),
                Some(reporter.as_mut()),
            )
        } else {
            self.hook_runner.run_pre_tool_use_with_context(
                tool_name,
                input,
                Some(&self.hook_abort_signal),
                None,
            )
        }
    }

    fn run_post_tool_use_hook(
        &mut self,
        tool_name: &str,
        input: &str,
        output: &str,
        is_error: bool,
    ) -> HookRunResult {
        if let Some(reporter) = self.hook_progress_reporter.as_mut() {
            self.hook_runner.run_post_tool_use_with_context(
                tool_name,
                input,
                output,
                is_error,
                Some(&self.hook_abort_signal),
                Some(reporter.as_mut()),
            )
        } else {
            self.hook_runner.run_post_tool_use_with_context(
                tool_name,
                input,
                output,
                is_error,
                Some(&self.hook_abort_signal),
                None,
            )
        }
    }

    fn run_post_tool_use_failure_hook(
        &mut self,
        tool_name: &str,
        input: &str,
        output: &str,
    ) -> HookRunResult {
        if let Some(reporter) = self.hook_progress_reporter.as_mut() {
            self.hook_runner.run_post_tool_use_failure_with_context(
                tool_name,
                input,
                output,
                Some(&self.hook_abort_signal),
                Some(reporter.as_mut()),
            )
        } else {
            self.hook_runner.run_post_tool_use_failure_with_context(
                tool_name,
                input,
                output,
                Some(&self.hook_abort_signal),
                None,
            )
        }
    }

    /// Run a session health probe to verify the runtime is functional after compaction.
    /// Returns Ok(()) if healthy, Err if the session appears broken.
    fn run_session_health_probe(&mut self) -> Result<(), String> {
        // Check if we have basic session integrity
        if self.session.messages.is_empty() && self.session.compaction.is_some() {
            // Freshly compacted with no messages - this is normal
            return Ok(());
        }

        // Verify tool executor is responsive with a non-destructive probe.
        // The pattern is chosen never to match; the point is that dispatch
        // returns, not what it finds. Scope the walk to the configured root
        // so an embedder with a wide cwd doesn't traverse the whole disk.
        let probe_input = match self.health_probe_root.as_ref() {
            Some(root) => format!(
                r#"{{"pattern": "*.health-check-probe-", "path": {}}}"#,
                Value::String(root.to_string_lossy().into_owned())
            ),
            None => r#"{"pattern": "*.health-check-probe-"}"#.to_owned(),
        };
        match self.tool_executor.execute("glob_search", &probe_input) {
            Ok(_) => Ok(()),
            Err(e) => Err(format!("Tool executor probe failed: {e}")),
        }
    }

    #[allow(clippy::too_many_lines)]
    pub fn run_turn(
        &mut self,
        user_input: impl Into<String>,
        mut prompter: Option<&mut dyn PermissionPrompter>,
    ) -> Result<TurnSummary, RuntimeError> {
        let user_input = user_input.into();

        // ROADMAP #38: Session-health canary - probe once per compaction.
        // Gating on `session.compaction.is_some()` fired on every turn for
        // the rest of the session's life, because that field is never
        // cleared once set. Consumed even when the probe is disabled, so
        // turning it back on does not fire for a compaction long past.
        if std::mem::take(&mut self.health_probe_pending) && self.health_probe_enabled {
            if let Err(error) = self.run_session_health_probe() {
                return Err(RuntimeError::new(format!(
                    "Session health probe failed after compaction: {error}. \
                     The session may be in an inconsistent state. \
                     Consider starting a fresh session with /session new."
                )));
            }
        }

        self.record_turn_started(&user_input);
        self.session
            .push_user_text(user_input)
            .map_err(|error| RuntimeError::new(error.to_string()))?;

        let mut assistant_messages = Vec::new();
        let mut tool_results = Vec::new();
        let mut prompt_cache_events = Vec::new();
        let mut iterations = 0;
        let mut auto_compaction = None;

        loop {
            iterations += 1;
            if iterations > self.max_iterations {
                let error = RuntimeError::new(
                    "conversation loop exceeded the maximum number of iterations",
                );
                self.record_turn_failed(iterations, &error);
                return Err(error);
            }

            // Why: compact before the call that would overflow, not after
            // the reply. Everything appended since the last call (that
            // reply, up to 64 KB of tool output per call, the new user
            // message) is only in the history now, so a check placed after
            // the reply let the next prompt reach the server over the
            // window. `maybe_auto_compact` projects the size from the last
            // reported prompt plus an estimate of what was appended since,
            // and trims tool results inside the preserved window when
            // compaction alone cannot bring it down (F42-150).
            if let Some(compaction) = self.maybe_auto_compact(true) {
                auto_compaction = Some(compaction);
            }

            let request = ApiRequest {
                system_prompt: self.system_prompt.clone(),
                messages: self.session.messages.clone(),
            };
            let baseline_message_count = request.messages.len();
            let events = match self.api_client.stream(request) {
                Ok(events) => events,
                Err(error) => {
                    self.record_turn_failed(iterations, &error);
                    return Err(error);
                }
            };
            let (assistant_message, usage, turn_prompt_cache_events) =
                match build_assistant_message(events) {
                    Ok(result) => result,
                    Err(error) => {
                        self.record_turn_failed(iterations, &error);
                        return Err(error);
                    }
                };
            if let Some(usage) = usage {
                self.usage_tracker.record(usage);
            }
            self.context_baseline = usage
                .map(|usage| {
                    u64::from(usage.input_tokens)
                        + u64::from(usage.cache_creation_input_tokens)
                        + u64::from(usage.cache_read_input_tokens)
                })
                .filter(|prompt_tokens| *prompt_tokens > 0)
                .map(|prompt_tokens| ContextBaseline {
                    prompt_tokens,
                    message_count: baseline_message_count,
                    compaction_count: compaction_count(&self.session),
                });
            prompt_cache_events.extend(turn_prompt_cache_events);
            let pending_tool_uses = assistant_message
                .blocks
                .iter()
                .filter_map(|block| match block {
                    ContentBlock::ToolUse { id, name, input } => {
                        Some((id.clone(), name.clone(), input.clone()))
                    }
                    _ => None,
                })
                .collect::<Vec<_>>();
            self.record_assistant_iteration(
                iterations,
                &assistant_message,
                pending_tool_uses.len(),
            );

            self.session
                .push_message(assistant_message.clone())
                .map_err(|error| RuntimeError::new(error.to_string()))?;
            assistant_messages.push(assistant_message);

            if pending_tool_uses.is_empty() {
                // Why: the terminal (no-tool) iteration checks too, so a turn
                // does not end with the history over the threshold (#3106).
                // The top-of-loop check would catch it on the next turn's
                // first call, but an embedder that persists or reports the
                // session between turns would see it oversized. It does not
                // trim tool results: no call is waiting on the room, the
                // next call's check trims if it still needs to, and a trim
                // here could cut what a compaction there would summarize.
                if let Some(compaction) = self.maybe_auto_compact(false) {
                    auto_compaction = Some(compaction);
                }
                break;
            }

            for (tool_use_id, tool_name, input) in pending_tool_uses {
                let pre_hook_result = self.run_pre_tool_use_hook(&tool_name, &input);
                let effective_input = pre_hook_result
                    .updated_input()
                    .map_or_else(|| input.clone(), ToOwned::to_owned);
                let permission_context = PermissionContext::new(
                    pre_hook_result.permission_override(),
                    pre_hook_result.permission_reason().map(ToOwned::to_owned),
                );

                let permission_outcome = if pre_hook_result.is_cancelled() {
                    PermissionOutcome::Deny {
                        reason: format_hook_message(
                            &pre_hook_result,
                            &format!("PreToolUse hook cancelled tool `{tool_name}`"),
                        ),
                    }
                } else if pre_hook_result.is_failed() {
                    PermissionOutcome::Deny {
                        reason: format_hook_message(
                            &pre_hook_result,
                            &format!("PreToolUse hook failed for tool `{tool_name}`"),
                        ),
                    }
                } else if pre_hook_result.is_denied() {
                    PermissionOutcome::Deny {
                        reason: format_hook_message(
                            &pre_hook_result,
                            &format!("PreToolUse hook denied tool `{tool_name}`"),
                        ),
                    }
                } else if let Some(prompt) = prompter.as_mut() {
                    self.permission_policy.authorize_with_context(
                        &tool_name,
                        &effective_input,
                        &permission_context,
                        Some(*prompt),
                    )
                } else {
                    self.permission_policy.authorize_with_context(
                        &tool_name,
                        &effective_input,
                        &permission_context,
                        None,
                    )
                };

                let result_message = match permission_outcome {
                    PermissionOutcome::Allow => {
                        self.record_tool_started(iterations, &tool_name);
                        let (mut output, mut is_error) =
                            match self.tool_executor.execute(&tool_name, &effective_input) {
                                Ok(output) => (output, false),
                                Err(error) => (error.to_string(), true),
                            };
                        output = merge_hook_feedback(pre_hook_result.messages(), output, false);

                        let post_hook_result = if is_error {
                            self.run_post_tool_use_failure_hook(
                                &tool_name,
                                &effective_input,
                                &output,
                            )
                        } else {
                            self.run_post_tool_use_hook(
                                &tool_name,
                                &effective_input,
                                &output,
                                false,
                            )
                        };
                        if post_hook_result.is_denied()
                            || post_hook_result.is_failed()
                            || post_hook_result.is_cancelled()
                        {
                            is_error = true;
                        }
                        output = merge_hook_feedback(
                            post_hook_result.messages(),
                            output,
                            post_hook_result.is_denied()
                                || post_hook_result.is_failed()
                                || post_hook_result.is_cancelled(),
                        );

                        ConversationMessage::tool_result(tool_use_id, tool_name, output, is_error)
                    }
                    PermissionOutcome::Deny { reason } => ConversationMessage::tool_result(
                        tool_use_id,
                        tool_name,
                        merge_hook_feedback(pre_hook_result.messages(), reason, true),
                        true,
                    ),
                };
                self.session
                    .push_message(result_message.clone())
                    .map_err(|error| RuntimeError::new(error.to_string()))?;
                self.record_tool_finished(iterations, &result_message);
                tool_results.push(result_message);
            }
        }

        let summary = TurnSummary {
            assistant_messages,
            tool_results,
            prompt_cache_events,
            iterations,
            usage: self.usage_tracker.cumulative_usage(),
            auto_compaction,
        };
        self.record_turn_completed(&summary);

        Ok(summary)
    }

    #[must_use]
    pub fn compact(&self, config: CompactionConfig) -> CompactionResult {
        compact_session(&self.session, config)
    }

    /// Estimated size of the conversation history alone.
    #[must_use]
    pub fn estimated_tokens(&self) -> usize {
        estimate_session_tokens(&self.session)
    }

    /// Estimated size of the system prompt as sent (every part).
    #[must_use]
    pub fn system_prompt_tokens(&self) -> u64 {
        estimate_system_prompt_tokens(&self.system_prompt) as u64
    }

    /// The tool-schema estimate set with [`Self::with_tool_schema_tokens`].
    #[must_use]
    pub fn tool_schema_tokens(&self) -> u64 {
        self.tool_schema_tokens
    }

    /// Estimated size of the whole next request: history, system prompt
    /// and tool schemas. The same estimate the auto-compaction trigger
    /// uses when no call has reported a prompt size to anchor on.
    #[must_use]
    pub fn estimated_context_tokens(&self) -> u64 {
        estimate_session_tokens(&self.session) as u64 + self.request_overhead_tokens()
    }

    /// What every request carries besides the history.
    fn request_overhead_tokens(&self) -> u64 {
        self.system_prompt_tokens() + self.tool_schema_tokens
    }

    #[must_use]
    pub fn usage(&self) -> &UsageTracker {
        &self.usage_tracker
    }

    #[must_use]
    pub fn session(&self) -> &Session {
        &self.session
    }

    pub fn api_client_mut(&mut self) -> &mut C {
        &mut self.api_client
    }

    pub fn session_mut(&mut self) -> &mut Session {
        &mut self.session
    }

    #[must_use]
    pub fn fork_session(&self, branch_name: Option<String>) -> Session {
        self.session.fork(branch_name)
    }

    #[must_use]
    pub fn into_session(self) -> Session {
        self.session
    }

    /// Trim oversized tool results so the projected request lands at the
    /// fit target (70% of the auto-compaction threshold), for an embedder's
    /// overflow recovery after it compacted. `None` when the projection is
    /// already there or nothing could be trimmed. Not reported to the
    /// context-fit reporter: the embedder reports its own recovery.
    pub fn trim_tool_results_to_fit(&mut self) -> Option<ContextFit> {
        let before = projected_context_tokens(
            self.context_baseline,
            &self.session,
            self.request_overhead_tokens(),
        );
        let trim = self.trim_tool_results_to_target();
        (trim.results_trimmed > 0).then(|| ContextFit {
            tokens_before: before,
            tokens_after: projected_context_tokens(
                self.context_baseline,
                &self.session,
                self.request_overhead_tokens(),
            ),
            limit_tokens: u64::from(self.auto_compaction_input_tokens_threshold),
            removed_message_count: 0,
            tool_results_trimmed: trim.results_trimmed,
            bytes_elided: trim.bytes_elided,
        })
    }

    fn fit_target(&self) -> u64 {
        u64::from(self.auto_compaction_input_tokens_threshold) * CONTEXT_FIT_TARGET_PERCENT / 100
    }

    /// Why: trimming is the last resort, run only when the projection is
    /// over the threshold and compaction could not bring it to the target.
    /// A result the server has already seen is part of its cached prefix,
    /// so cutting it costs a re-prefill from that message on; results
    /// appended since the last call are cut first (`trim_tool_results`).
    /// After a compaction the whole prefix is new anyway, so all results
    /// are fair game. A cut inside the reported prefix lowers the baseline
    /// by the estimate of what was cut, so the projection stays anchored on
    /// the provider's real count.
    fn trim_tool_results_to_target(&mut self) -> ToolResultTrim {
        let target = self.fit_target();
        let projected = projected_context_tokens(
            self.context_baseline,
            &self.session,
            self.request_overhead_tokens(),
        );
        if projected <= target {
            return ToolResultTrim::default();
        }
        let baseline = self
            .context_baseline
            .filter(|base| baseline_applies(*base, &self.session));
        let protect_before = baseline.map_or(0, |base| base.message_count);
        let prefix_before = estimate_messages_tokens(&self.session.messages[..protect_before]);
        let excess = usize::try_from(projected - target).unwrap_or(usize::MAX);
        let trim = trim_tool_results(&mut self.session.messages, excess, protect_before);
        if let Some(mut base) = baseline {
            let prefix_after = estimate_messages_tokens(&self.session.messages[..protect_before]);
            base.prompt_tokens = base
                .prompt_tokens
                .saturating_sub(prefix_before.saturating_sub(prefix_after) as u64);
            self.context_baseline = Some(base);
        }
        trim
    }

    fn maybe_auto_compact(&mut self, trim: bool) -> Option<AutoCompactionEvent> {
        let before = projected_context_tokens(
            self.context_baseline,
            &self.session,
            self.request_overhead_tokens(),
        );
        if before < u64::from(self.auto_compaction_input_tokens_threshold) {
            return None;
        }

        let result = compact_session(
            &self.session,
            CompactionConfig {
                max_estimated_tokens: 0,
                ..CompactionConfig::default()
            },
        );
        let removed = result.removed_message_count;
        if removed > 0 {
            self.session = result.compacted_session;
            // The reported prompt measured the history just replaced.
            self.context_baseline = None;
            self.health_probe_pending = true;
        }
        let trimmed = if trim {
            self.trim_tool_results_to_target()
        } else {
            ToolResultTrim::default()
        };
        if removed == 0 && trimmed.results_trimmed == 0 {
            return None;
        }
        let fit = ContextFit {
            tokens_before: before,
            tokens_after: projected_context_tokens(
                self.context_baseline,
                &self.session,
                self.request_overhead_tokens(),
            ),
            limit_tokens: u64::from(self.auto_compaction_input_tokens_threshold),
            removed_message_count: removed,
            tool_results_trimmed: trimmed.results_trimmed,
            bytes_elided: trimmed.bytes_elided,
        };
        if let Some(reporter) = self.context_fit_reporter.as_mut() {
            reporter(&fit);
        }
        (removed > 0).then_some(AutoCompactionEvent {
            removed_message_count: removed,
        })
    }

    fn record_turn_started(&self, user_input: &str) {
        let Some(session_tracer) = &self.session_tracer else {
            return;
        };

        let mut attributes = Map::new();
        attributes.insert(
            "user_input".to_string(),
            Value::String(user_input.to_string()),
        );
        session_tracer.record("turn_started", attributes);
    }

    fn record_assistant_iteration(
        &self,
        iteration: usize,
        assistant_message: &ConversationMessage,
        pending_tool_use_count: usize,
    ) {
        let Some(session_tracer) = &self.session_tracer else {
            return;
        };

        let mut attributes = Map::new();
        attributes.insert("iteration".to_string(), Value::from(iteration as u64));
        attributes.insert(
            "assistant_blocks".to_string(),
            Value::from(assistant_message.blocks.len() as u64),
        );
        attributes.insert(
            "pending_tool_use_count".to_string(),
            Value::from(pending_tool_use_count as u64),
        );
        session_tracer.record("assistant_iteration_completed", attributes);
    }

    fn record_tool_started(&self, iteration: usize, tool_name: &str) {
        let Some(session_tracer) = &self.session_tracer else {
            return;
        };

        let mut attributes = Map::new();
        attributes.insert("iteration".to_string(), Value::from(iteration as u64));
        attributes.insert(
            "tool_name".to_string(),
            Value::String(tool_name.to_string()),
        );
        session_tracer.record("tool_execution_started", attributes);
    }

    fn record_tool_finished(&self, iteration: usize, result_message: &ConversationMessage) {
        let Some(session_tracer) = &self.session_tracer else {
            return;
        };

        let Some(ContentBlock::ToolResult {
            tool_name,
            is_error,
            ..
        }) = result_message.blocks.first()
        else {
            return;
        };

        let mut attributes = Map::new();
        attributes.insert("iteration".to_string(), Value::from(iteration as u64));
        attributes.insert("tool_name".to_string(), Value::String(tool_name.clone()));
        attributes.insert("is_error".to_string(), Value::Bool(*is_error));
        session_tracer.record("tool_execution_finished", attributes);
    }

    fn record_turn_completed(&self, summary: &TurnSummary) {
        let Some(session_tracer) = &self.session_tracer else {
            return;
        };

        let mut attributes = Map::new();
        attributes.insert(
            "iterations".to_string(),
            Value::from(summary.iterations as u64),
        );
        attributes.insert(
            "assistant_messages".to_string(),
            Value::from(summary.assistant_messages.len() as u64),
        );
        attributes.insert(
            "tool_results".to_string(),
            Value::from(summary.tool_results.len() as u64),
        );
        attributes.insert(
            "prompt_cache_events".to_string(),
            Value::from(summary.prompt_cache_events.len() as u64),
        );
        session_tracer.record("turn_completed", attributes);
    }

    fn record_turn_failed(&self, iteration: usize, error: &RuntimeError) {
        let Some(session_tracer) = &self.session_tracer else {
            return;
        };

        let mut attributes = Map::new();
        attributes.insert("iteration".to_string(), Value::from(iteration as u64));
        attributes.insert("error".to_string(), Value::String(error.to_string()));
        session_tracer.record("turn_failed", attributes);
    }
}

/// Reads the automatic compaction threshold from the environment.
#[must_use]
pub fn auto_compaction_threshold_from_env() -> u32 {
    parse_auto_compaction_threshold(
        std::env::var(AUTO_COMPACTION_THRESHOLD_ENV_VAR)
            .ok()
            .as_deref(),
    )
}

#[must_use]
fn parse_auto_compaction_threshold(value: Option<&str>) -> u32 {
    value
        .and_then(|raw| raw.trim().parse::<u32>().ok())
        .filter(|threshold| *threshold > 0)
        .unwrap_or(DEFAULT_AUTO_COMPACTION_INPUT_TOKENS_THRESHOLD)
}

fn compaction_count(session: &Session) -> u32 {
    session.compaction.as_ref().map_or(0, |c| c.count)
}

/// The size the next request will have, for the auto-compaction trigger.
///
/// Why: the trigger keys on the *current* context size, never the
/// cumulative input counter, which only grows and so compacted after every
/// turn once crossed. The provider's last reported prompt (input + cache
/// creation + cache read, so cached and uncached providers agree) is exact
/// for the history it was measured on; the messages appended since (the
/// reply, tool output, a new user message) are not in it, so they are added
/// as a local estimate. When no call has reported usage, or the history was
/// rewritten since (compaction, an embedder's `/clear` or `/compact`
/// through `session_mut`), the whole request is estimated instead.
///
/// Why: that estimate adds `overhead` (system prompt plus tool schemas,
/// `request_overhead_tokens`), because the provider's count includes them.
/// Without it the projection dropped by that much whenever the baseline
/// lapsed, so right after a compaction the trigger and the 70% fit target
/// let through a request the next reported count put over the threshold.
/// With it, compaction fires at the same history size with or without a
/// baseline (`fallback_projection_counts_the_system_prompt`,
/// `fallback_projection_counts_tool_schemas`).
fn projected_context_tokens(
    baseline: Option<ContextBaseline>,
    session: &Session,
    overhead: u64,
) -> u64 {
    match baseline {
        Some(base) if baseline_applies(base, session) => {
            base.prompt_tokens
                + estimate_messages_tokens(&session.messages[base.message_count..]) as u64
        }
        _ => estimate_session_tokens(session) as u64 + overhead,
    }
}

/// The baseline was measured on this session's current history.
fn baseline_applies(base: ContextBaseline, session: &Session) -> bool {
    base.message_count <= session.messages.len()
        && base.compaction_count == compaction_count(session)
}

fn build_assistant_message(
    events: Vec<AssistantEvent>,
) -> Result<
    (
        ConversationMessage,
        Option<TokenUsage>,
        Vec<PromptCacheEvent>,
    ),
    RuntimeError,
> {
    let mut text = String::new();
    let mut blocks = Vec::new();
    let mut prompt_cache_events = Vec::new();
    let mut finished = false;
    let mut usage = None;

    for event in events {
        match event {
            AssistantEvent::Thinking {
                thinking,
                signature,
            } => {
                flush_text_block(&mut text, &mut blocks);
                blocks.push(ContentBlock::Thinking {
                    thinking,
                    signature,
                });
            }
            AssistantEvent::TextDelta(delta) => text.push_str(&delta),
            AssistantEvent::ToolUse { id, name, input } => {
                flush_text_block(&mut text, &mut blocks);
                blocks.push(ContentBlock::ToolUse { id, name, input });
            }
            AssistantEvent::Usage(value) => usage = Some(value),
            AssistantEvent::PromptCache(event) => prompt_cache_events.push(event),
            AssistantEvent::MessageStop => {
                finished = true;
            }
        }
    }

    flush_text_block(&mut text, &mut blocks);

    if !finished {
        return Err(RuntimeError::new(
            "assistant stream ended without a message stop event",
        ));
    }
    if blocks.is_empty() {
        return Err(RuntimeError::new("assistant stream produced no content"));
    }

    Ok((
        ConversationMessage::assistant_with_usage(blocks, usage),
        usage,
        prompt_cache_events,
    ))
}

fn flush_text_block(text: &mut String, blocks: &mut Vec<ContentBlock>) {
    if !text.is_empty() {
        blocks.push(ContentBlock::Text {
            text: std::mem::take(text),
        });
    }
}

fn format_hook_message(result: &HookRunResult, fallback: &str) -> String {
    if result.messages().is_empty() {
        fallback.to_string()
    } else {
        result.messages().join("\n")
    }
}

fn merge_hook_feedback(messages: &[String], output: String, is_error: bool) -> String {
    if messages.is_empty() {
        return output;
    }

    let mut sections = Vec::new();
    if !output.trim().is_empty() {
        sections.push(output);
    }
    let label = if is_error {
        "Hook feedback (error)"
    } else {
        "Hook feedback"
    };
    sections.push(format!("{label}:\n{}", messages.join("\n")));
    sections.join("\n\n")
}

type ToolHandler = Box<dyn FnMut(&str) -> Result<String, ToolError>>;

/// Simple in-memory tool executor for tests and lightweight integrations.
#[derive(Default)]
pub struct StaticToolExecutor {
    handlers: BTreeMap<String, ToolHandler>,
}

impl StaticToolExecutor {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn register(
        mut self,
        tool_name: impl Into<String>,
        handler: impl FnMut(&str) -> Result<String, ToolError> + 'static,
    ) -> Self {
        self.handlers.insert(tool_name.into(), Box::new(handler));
        self
    }
}

impl ToolExecutor for StaticToolExecutor {
    fn execute(&mut self, tool_name: &str, input: &str) -> Result<String, ToolError> {
        self.handlers
            .get_mut(tool_name)
            .ok_or_else(|| ToolError::new(format!("unknown tool: {tool_name}")))?(input)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        build_assistant_message, parse_auto_compaction_threshold, projected_context_tokens,
        ApiClient, ApiRequest, AssistantEvent, AutoCompactionEvent, ContextBaseline,
        ConversationRuntime, PromptCacheEvent, RuntimeError, StaticToolExecutor, ToolExecutor,
        DEFAULT_AUTO_COMPACTION_INPUT_TOKENS_THRESHOLD,
    };
    use crate::compact::{estimate_messages_tokens, estimate_session_tokens, CompactionConfig};
    use crate::config::{RuntimeFeatureConfig, RuntimeHookConfig};
    use crate::permissions::{
        PermissionMode, PermissionPolicy, PermissionPromptDecision, PermissionPrompter,
        PermissionRequest,
    };
    use crate::prompt::{ProjectContext, SystemPromptBuilder};
    use crate::session::{ContentBlock, MessageRole, Session};
    use crate::usage::TokenUsage;
    use crate::ToolError;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{SystemTime, UNIX_EPOCH};
    use telemetry::{MemoryTelemetrySink, SessionTracer, TelemetryEvent};

    struct ScriptedApiClient {
        call_count: usize,
    }

    impl ApiClient for ScriptedApiClient {
        fn stream(&mut self, request: ApiRequest) -> Result<Vec<AssistantEvent>, RuntimeError> {
            self.call_count += 1;
            match self.call_count {
                1 => {
                    assert!(request
                        .messages
                        .iter()
                        .any(|message| message.role == MessageRole::User));
                    Ok(vec![
                        AssistantEvent::TextDelta("Let me calculate that.".to_string()),
                        AssistantEvent::ToolUse {
                            id: "tool-1".to_string(),
                            name: "add".to_string(),
                            input: "2,2".to_string(),
                        },
                        AssistantEvent::Usage(TokenUsage {
                            input_tokens: 20,
                            output_tokens: 6,
                            cache_creation_input_tokens: 1,
                            cache_read_input_tokens: 2,
                        }),
                        AssistantEvent::MessageStop,
                    ])
                }
                2 => {
                    let last_message = request
                        .messages
                        .last()
                        .expect("tool result should be present");
                    assert_eq!(last_message.role, MessageRole::Tool);
                    Ok(vec![
                        AssistantEvent::TextDelta("The answer is 4.".to_string()),
                        AssistantEvent::Usage(TokenUsage {
                            input_tokens: 24,
                            output_tokens: 4,
                            cache_creation_input_tokens: 1,
                            cache_read_input_tokens: 3,
                        }),
                        AssistantEvent::PromptCache(PromptCacheEvent {
                            unexpected: true,
                            reason:
                                "cache read tokens dropped while prompt fingerprint remained stable"
                                    .to_string(),
                            previous_cache_read_input_tokens: 6_000,
                            current_cache_read_input_tokens: 1_000,
                            token_drop: 5_000,
                        }),
                        AssistantEvent::MessageStop,
                    ])
                }
                _ => unreachable!("extra API call"),
            }
        }
    }

    struct PromptAllowOnce;

    impl PermissionPrompter for PromptAllowOnce {
        fn decide(&mut self, request: &PermissionRequest) -> PermissionPromptDecision {
            assert_eq!(request.tool_name, "add");
            PermissionPromptDecision::Allow
        }
    }

    #[test]
    fn runs_user_to_tool_to_result_loop_end_to_end_and_tracks_usage() {
        let api_client = ScriptedApiClient { call_count: 0 };
        let tool_executor = StaticToolExecutor::new().register("add", |input| {
            let total = input
                .split(',')
                .map(|part| part.parse::<i32>().expect("input must be valid integer"))
                .sum::<i32>();
            Ok(total.to_string())
        });
        let permission_policy = PermissionPolicy::new(PermissionMode::WorkspaceWrite);
        let system_prompt = SystemPromptBuilder::new()
            .with_project_context(ProjectContext {
                cwd: PathBuf::from("/tmp/project"),
                current_date: "2026-03-31".to_string(),
                git_status: None,
                git_diff: None,
                git_context: None,
                instruction_files: Vec::new(),
            })
            .with_os("linux", "6.8")
            .build();
        let mut runtime = ConversationRuntime::new(
            Session::new(),
            api_client,
            tool_executor,
            permission_policy,
            system_prompt,
        );

        let summary = runtime
            .run_turn("what is 2 + 2?", Some(&mut PromptAllowOnce))
            .expect("conversation loop should succeed");

        assert_eq!(summary.iterations, 2);
        assert_eq!(summary.assistant_messages.len(), 2);
        assert_eq!(summary.tool_results.len(), 1);
        assert_eq!(summary.prompt_cache_events.len(), 1);
        assert_eq!(runtime.session().messages.len(), 4);
        assert_eq!(summary.usage.output_tokens, 10);
        assert_eq!(summary.auto_compaction, None);
        assert!(matches!(
            runtime.session().messages[1].blocks[1],
            ContentBlock::ToolUse { .. }
        ));
        assert!(matches!(
            runtime.session().messages[2].blocks[0],
            ContentBlock::ToolResult {
                is_error: false,
                ..
            }
        ));
    }

    #[test]
    fn records_runtime_session_trace_events() {
        let sink = Arc::new(MemoryTelemetrySink::default());
        let tracer = SessionTracer::new("session-runtime", sink.clone());
        let mut runtime = ConversationRuntime::new(
            Session::new(),
            ScriptedApiClient { call_count: 0 },
            StaticToolExecutor::new().register("add", |_input| Ok("4".to_string())),
            PermissionPolicy::new(PermissionMode::WorkspaceWrite),
            vec!["system".to_string()],
        )
        .with_session_tracer(tracer);

        runtime
            .run_turn("what is 2 + 2?", Some(&mut PromptAllowOnce))
            .expect("conversation loop should succeed");

        let events = sink.events();
        let trace_names = events
            .iter()
            .filter_map(|event| match event {
                TelemetryEvent::SessionTrace(trace) => Some(trace.name.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();

        assert!(trace_names.contains(&"turn_started"));
        assert!(trace_names.contains(&"assistant_iteration_completed"));
        assert!(trace_names.contains(&"tool_execution_started"));
        assert!(trace_names.contains(&"tool_execution_finished"));
        assert!(trace_names.contains(&"turn_completed"));
    }

    #[test]
    fn records_denied_tool_results_when_prompt_rejects() {
        struct RejectPrompter;
        impl PermissionPrompter for RejectPrompter {
            fn decide(&mut self, _request: &PermissionRequest) -> PermissionPromptDecision {
                PermissionPromptDecision::Deny {
                    reason: "not now".to_string(),
                }
            }
        }

        struct SingleCallApiClient;
        impl ApiClient for SingleCallApiClient {
            fn stream(&mut self, request: ApiRequest) -> Result<Vec<AssistantEvent>, RuntimeError> {
                if request
                    .messages
                    .iter()
                    .any(|message| message.role == MessageRole::Tool)
                {
                    return Ok(vec![
                        AssistantEvent::TextDelta("I could not use the tool.".to_string()),
                        AssistantEvent::MessageStop,
                    ]);
                }
                Ok(vec![
                    AssistantEvent::ToolUse {
                        id: "tool-1".to_string(),
                        name: "blocked".to_string(),
                        input: "secret".to_string(),
                    },
                    AssistantEvent::MessageStop,
                ])
            }
        }

        let mut runtime = ConversationRuntime::new(
            Session::new(),
            SingleCallApiClient,
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::WorkspaceWrite),
            vec!["system".to_string()],
        );

        let summary = runtime
            .run_turn("use the tool", Some(&mut RejectPrompter))
            .expect("conversation should continue after denied tool");

        assert_eq!(summary.tool_results.len(), 1);
        assert!(matches!(
            &summary.tool_results[0].blocks[0],
            ContentBlock::ToolResult { is_error: true, output, .. } if output == "not now"
        ));
    }

    #[test]
    fn denies_tool_use_when_pre_tool_hook_blocks() {
        struct SingleCallApiClient;
        impl ApiClient for SingleCallApiClient {
            fn stream(&mut self, request: ApiRequest) -> Result<Vec<AssistantEvent>, RuntimeError> {
                if request
                    .messages
                    .iter()
                    .any(|message| message.role == MessageRole::Tool)
                {
                    return Ok(vec![
                        AssistantEvent::TextDelta("blocked".to_string()),
                        AssistantEvent::MessageStop,
                    ]);
                }
                Ok(vec![
                    AssistantEvent::ToolUse {
                        id: "tool-1".to_string(),
                        name: "blocked".to_string(),
                        input: r#"{"path":"secret.txt"}"#.to_string(),
                    },
                    AssistantEvent::MessageStop,
                ])
            }
        }

        let mut runtime = ConversationRuntime::new_with_features(
            Session::new(),
            SingleCallApiClient,
            StaticToolExecutor::new().register("blocked", |_input| {
                panic!("tool should not execute when hook denies")
            }),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
            &RuntimeFeatureConfig::default().with_hooks(RuntimeHookConfig::new(
                vec![shell_snippet("printf 'blocked by hook'; exit 2")],
                Vec::new(),
                Vec::new(),
            )),
        );

        let summary = runtime
            .run_turn("use the tool", None)
            .expect("conversation should continue after hook denial");

        assert_eq!(summary.tool_results.len(), 1);
        let ContentBlock::ToolResult {
            is_error, output, ..
        } = &summary.tool_results[0].blocks[0]
        else {
            panic!("expected tool result block");
        };
        assert!(
            *is_error,
            "hook denial should produce an error result: {output}"
        );
        assert!(
            output.contains("denied tool") || output.contains("blocked by hook"),
            "unexpected hook denial output: {output:?}"
        );
    }

    #[test]
    fn denies_tool_use_when_pre_tool_hook_fails() {
        struct SingleCallApiClient;
        impl ApiClient for SingleCallApiClient {
            fn stream(&mut self, request: ApiRequest) -> Result<Vec<AssistantEvent>, RuntimeError> {
                if request
                    .messages
                    .iter()
                    .any(|message| message.role == MessageRole::Tool)
                {
                    return Ok(vec![
                        AssistantEvent::TextDelta("failed".to_string()),
                        AssistantEvent::MessageStop,
                    ]);
                }
                Ok(vec![
                    AssistantEvent::ToolUse {
                        id: "tool-1".to_string(),
                        name: "blocked".to_string(),
                        input: r#"{"path":"secret.txt"}"#.to_string(),
                    },
                    AssistantEvent::MessageStop,
                ])
            }
        }

        // given
        let mut runtime = ConversationRuntime::new_with_features(
            Session::new(),
            SingleCallApiClient,
            StaticToolExecutor::new().register("blocked", |_input| {
                panic!("tool should not execute when hook fails")
            }),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
            &RuntimeFeatureConfig::default().with_hooks(RuntimeHookConfig::new(
                vec![shell_snippet("printf 'broken hook'; exit 1")],
                Vec::new(),
                Vec::new(),
            )),
        );

        // when
        let summary = runtime
            .run_turn("use the tool", None)
            .expect("conversation should continue after hook failure");

        // then
        assert_eq!(summary.tool_results.len(), 1);
        let ContentBlock::ToolResult {
            is_error, output, ..
        } = &summary.tool_results[0].blocks[0]
        else {
            panic!("expected tool result block");
        };
        assert!(
            *is_error,
            "hook failure should produce an error result: {output}"
        );
        assert!(
            output.contains("exited with status 1") || output.contains("broken hook"),
            "unexpected hook failure output: {output:?}"
        );
    }

    #[test]
    fn appends_post_tool_hook_feedback_to_tool_result() {
        struct TwoCallApiClient {
            calls: usize,
        }

        impl ApiClient for TwoCallApiClient {
            fn stream(&mut self, request: ApiRequest) -> Result<Vec<AssistantEvent>, RuntimeError> {
                self.calls += 1;
                match self.calls {
                    1 => Ok(vec![
                        AssistantEvent::ToolUse {
                            id: "tool-1".to_string(),
                            name: "add".to_string(),
                            input: r#"{"lhs":2,"rhs":2}"#.to_string(),
                        },
                        AssistantEvent::MessageStop,
                    ]),
                    2 => {
                        assert!(request
                            .messages
                            .iter()
                            .any(|message| message.role == MessageRole::Tool));
                        Ok(vec![
                            AssistantEvent::TextDelta("done".to_string()),
                            AssistantEvent::MessageStop,
                        ])
                    }
                    _ => unreachable!("extra API call"),
                }
            }
        }

        let mut runtime = ConversationRuntime::new_with_features(
            Session::new(),
            TwoCallApiClient { calls: 0 },
            StaticToolExecutor::new().register("add", |_input| Ok("4".to_string())),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
            &RuntimeFeatureConfig::default().with_hooks(RuntimeHookConfig::new(
                vec![shell_snippet("printf 'pre hook ran'")],
                vec![shell_snippet("printf 'post hook ran'")],
                Vec::new(),
            )),
        );

        let summary = runtime
            .run_turn("use add", None)
            .expect("tool loop succeeds");

        assert_eq!(summary.tool_results.len(), 1);
        let ContentBlock::ToolResult {
            is_error, output, ..
        } = &summary.tool_results[0].blocks[0]
        else {
            panic!("expected tool result block");
        };
        assert!(
            !*is_error,
            "post hook should preserve non-error result: {output:?}"
        );
        assert!(
            output.contains('4'),
            "tool output missing value: {output:?}"
        );
        assert!(
            output.contains("pre hook ran"),
            "tool output missing pre hook feedback: {output:?}"
        );
        assert!(
            output.contains("post hook ran"),
            "tool output missing post hook feedback: {output:?}"
        );
    }

    #[test]
    fn appends_post_tool_use_failure_hook_feedback_to_tool_result() {
        struct TwoCallApiClient {
            calls: usize,
        }

        impl ApiClient for TwoCallApiClient {
            fn stream(&mut self, request: ApiRequest) -> Result<Vec<AssistantEvent>, RuntimeError> {
                self.calls += 1;
                match self.calls {
                    1 => Ok(vec![
                        AssistantEvent::ToolUse {
                            id: "tool-1".to_string(),
                            name: "fail".to_string(),
                            input: r#"{"path":"README.md"}"#.to_string(),
                        },
                        AssistantEvent::MessageStop,
                    ]),
                    2 => {
                        assert!(request
                            .messages
                            .iter()
                            .any(|message| message.role == MessageRole::Tool));
                        Ok(vec![
                            AssistantEvent::TextDelta("done".to_string()),
                            AssistantEvent::MessageStop,
                        ])
                    }
                    _ => unreachable!("extra API call"),
                }
            }
        }

        // given
        let mut runtime = ConversationRuntime::new_with_features(
            Session::new(),
            TwoCallApiClient { calls: 0 },
            StaticToolExecutor::new()
                .register("fail", |_input| Err(ToolError::new("tool exploded"))),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
            &RuntimeFeatureConfig::default().with_hooks(RuntimeHookConfig::new(
                Vec::new(),
                vec![shell_snippet("printf 'post hook should not run'")],
                vec![shell_snippet("printf 'failure hook ran'")],
            )),
        );

        // when
        let summary = runtime
            .run_turn("use fail", None)
            .expect("tool loop succeeds");

        // then
        assert_eq!(summary.tool_results.len(), 1);
        let ContentBlock::ToolResult {
            is_error, output, ..
        } = &summary.tool_results[0].blocks[0]
        else {
            panic!("expected tool result block");
        };
        assert!(
            *is_error,
            "failure hook path should preserve error result: {output:?}"
        );
        assert!(
            output.contains("tool exploded"),
            "tool output missing failure reason: {output:?}"
        );
        assert!(
            output.contains("failure hook ran"),
            "tool output missing failure hook feedback: {output:?}"
        );
        assert!(
            !output.contains("post hook should not run"),
            "normal post hook should not run on tool failure: {output:?}"
        );
    }

    #[test]
    fn reconstructs_usage_tracker_from_restored_session() {
        struct SimpleApi;
        impl ApiClient for SimpleApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Ok(vec![
                    AssistantEvent::TextDelta("done".to_string()),
                    AssistantEvent::MessageStop,
                ])
            }
        }

        let mut session = Session::new();
        session
            .messages
            .push(crate::session::ConversationMessage::assistant_with_usage(
                vec![ContentBlock::Text {
                    text: "earlier".to_string(),
                }],
                Some(TokenUsage {
                    input_tokens: 11,
                    output_tokens: 7,
                    cache_creation_input_tokens: 2,
                    cache_read_input_tokens: 1,
                }),
            ));

        let runtime = ConversationRuntime::new(
            session,
            SimpleApi,
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        );

        assert_eq!(runtime.usage().turns(), 1);
        assert_eq!(runtime.usage().cumulative_usage().total_tokens(), 21);
    }

    #[test]
    fn compacts_session_after_turns() {
        struct SimpleApi;
        impl ApiClient for SimpleApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Ok(vec![
                    AssistantEvent::TextDelta("done".to_string()),
                    AssistantEvent::MessageStop,
                ])
            }
        }

        let mut runtime = ConversationRuntime::new(
            Session::new(),
            SimpleApi,
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        );
        runtime.run_turn("a", None).expect("turn a");
        runtime.run_turn("b", None).expect("turn b");
        runtime.run_turn("c", None).expect("turn c");

        let result = runtime.compact(CompactionConfig {
            preserve_recent_messages: 2,
            max_estimated_tokens: 1,
        });
        assert!(result.summary.contains("Conversation summary"));
        assert_eq!(
            result.compacted_session.messages[0].role,
            MessageRole::System
        );
        assert_eq!(
            result.compacted_session.session_id,
            runtime.session().session_id
        );
        assert!(result.compacted_session.compaction.is_some());
    }

    #[test]
    fn persists_conversation_turn_messages_to_jsonl_session() {
        struct SimpleApi;
        impl ApiClient for SimpleApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Ok(vec![
                    AssistantEvent::TextDelta("done".to_string()),
                    AssistantEvent::MessageStop,
                ])
            }
        }

        let path = temp_session_path("persisted-turn");
        let session = Session::new().with_persistence_path(path.clone());
        let mut runtime = ConversationRuntime::new(
            session,
            SimpleApi,
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        );

        runtime
            .run_turn("persist this turn", None)
            .expect("turn should succeed");

        let restored = Session::load_from_path(&path).expect("persisted session should reload");
        fs::remove_file(&path).expect("temp session file should be removable");

        assert_eq!(restored.messages.len(), 2);
        assert_eq!(restored.messages[0].role, MessageRole::User);
        assert_eq!(restored.messages[1].role, MessageRole::Assistant);
        assert_eq!(restored.session_id, runtime.session().session_id);
    }

    #[test]
    fn forks_runtime_session_without_mutating_original() {
        let mut session = Session::new();
        session
            .push_user_text("branch me")
            .expect("message should append");

        let runtime = ConversationRuntime::new(
            session.clone(),
            ScriptedApiClient { call_count: 0 },
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        );

        let forked = runtime.fork_session(Some("alt-path".to_string()));

        assert_eq!(forked.messages, session.messages);
        assert_ne!(forked.session_id, session.session_id);
        assert_eq!(
            forked
                .fork
                .as_ref()
                .map(|fork| (fork.parent_session_id.as_str(), fork.branch_name.as_deref())),
            Some((session.session_id.as_str(), Some("alt-path")))
        );
        assert!(runtime.session().fork.is_none());
    }

    fn temp_session_path(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time should be after epoch")
            .as_nanos();
        std::env::temp_dir().join(format!("runtime-conversation-{label}-{nanos}.json"))
    }

    #[cfg(windows)]
    fn shell_snippet(script: &str) -> String {
        script.replace('\'', "\"")
    }

    #[cfg(not(windows))]
    fn shell_snippet(script: &str) -> String {
        script.to_string()
    }

    #[test]
    fn auto_compacts_when_context_size_crosses_threshold() {
        struct SimpleApi;
        impl ApiClient for SimpleApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Ok(vec![
                    AssistantEvent::TextDelta("done".to_string()),
                    AssistantEvent::Usage(TokenUsage {
                        input_tokens: 120_000,
                        output_tokens: 4,
                        cache_creation_input_tokens: 0,
                        cache_read_input_tokens: 0,
                    }),
                    AssistantEvent::MessageStop,
                ])
            }
        }

        let mut session = Session::new();
        session.messages = vec![
            crate::session::ConversationMessage::user_text("one"),
            crate::session::ConversationMessage::assistant(vec![ContentBlock::Text {
                text: "two".to_string(),
            }]),
            crate::session::ConversationMessage::user_text("three"),
            crate::session::ConversationMessage::assistant(vec![ContentBlock::Text {
                text: "four".to_string(),
            }]),
        ];

        let mut runtime = ConversationRuntime::new(
            session,
            SimpleApi,
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        )
        .with_auto_compaction_input_tokens_threshold(100_000);

        let summary = runtime
            .run_turn("trigger", None)
            .expect("turn should succeed");

        assert_eq!(
            summary.auto_compaction,
            Some(AutoCompactionEvent {
                removed_message_count: 2,
            })
        );
        assert_eq!(runtime.session().messages[0].role, MessageRole::System);
    }

    /// Regression: the trigger must compare the *latest* request's context
    /// size, not the cumulative input counter. Cumulative only grows, so
    /// under the old check two modest turns (60k each) crossed a 100k
    /// threshold and compaction fired on every turn thereafter.
    #[test]
    fn cumulative_usage_across_turns_does_not_trigger_auto_compaction() {
        struct SimpleApi;
        impl ApiClient for SimpleApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Ok(vec![
                    AssistantEvent::TextDelta("done".to_string()),
                    AssistantEvent::Usage(TokenUsage {
                        input_tokens: 60_000,
                        output_tokens: 4,
                        cache_creation_input_tokens: 0,
                        cache_read_input_tokens: 0,
                    }),
                    AssistantEvent::MessageStop,
                ])
            }
        }

        let mut session = Session::new();
        session.messages = vec![
            crate::session::ConversationMessage::user_text("one"),
            crate::session::ConversationMessage::assistant(vec![ContentBlock::Text {
                text: "two".to_string(),
            }]),
            crate::session::ConversationMessage::user_text("three"),
            crate::session::ConversationMessage::assistant(vec![ContentBlock::Text {
                text: "four".to_string(),
            }]),
        ];

        let mut runtime = ConversationRuntime::new(
            session,
            SimpleApi,
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        )
        .with_auto_compaction_input_tokens_threshold(100_000);

        for turn in 0..3 {
            let summary = runtime
                .run_turn(format!("turn {turn}"), None)
                .expect("turn should succeed");
            assert_eq!(
                summary.auto_compaction, None,
                "turn {turn}: 60k-token context must not compact under a 100k \
                 threshold, regardless of cumulative usage"
            );
        }
        assert!(runtime.usage().cumulative_usage().input_tokens > 100_000);
        assert_ne!(runtime.session().messages[0].role, MessageRole::System);
    }

    /// Regression (F42-118): the trigger ran after each reply, before the
    /// tool output it asked for was appended, and read the prompt size the
    /// *previous* call reported. A 50k prompt plus a ~60k tool result went
    /// to the server as one 110k request under a 100k threshold. The check
    /// now runs before every call on the projected size.
    #[test]
    fn compacts_before_the_call_that_tool_output_would_overflow() {
        struct ToolThenTextApi {
            calls: usize,
            second_request_opened_with: Option<MessageRole>,
        }
        impl ApiClient for ToolThenTextApi {
            fn stream(&mut self, request: ApiRequest) -> Result<Vec<AssistantEvent>, RuntimeError> {
                self.calls += 1;
                let usage = AssistantEvent::Usage(TokenUsage {
                    input_tokens: 50_000,
                    output_tokens: 4,
                    cache_creation_input_tokens: 0,
                    cache_read_input_tokens: 0,
                });
                if self.calls == 1 {
                    return Ok(vec![
                        AssistantEvent::ToolUse {
                            id: "tool-1".to_string(),
                            name: "big".to_string(),
                            input: "{}".to_string(),
                        },
                        usage,
                        AssistantEvent::MessageStop,
                    ]);
                }
                self.second_request_opened_with = request.messages.first().map(|m| m.role);
                Ok(vec![
                    AssistantEvent::TextDelta("done".to_string()),
                    usage,
                    AssistantEvent::MessageStop,
                ])
            }
        }

        let mut session = Session::new();
        for text in ["one", "two", "three", "four"] {
            session.push_user_text(text).expect("seed message");
        }
        // ~60k estimated tokens at 4 bytes per token.
        let executor = StaticToolExecutor::new().register("big", |_input| Ok("x".repeat(240_000)));
        let mut runtime = ConversationRuntime::new(
            session,
            ToolThenTextApi {
                calls: 0,
                second_request_opened_with: None,
            },
            executor,
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        )
        .with_auto_compaction_input_tokens_threshold(100_000);

        let summary = runtime.run_turn("go", None).expect("turn should succeed");

        assert!(summary.auto_compaction.is_some(), "expected a compaction");
        assert_eq!(
            runtime.api_client_mut().second_request_opened_with,
            Some(MessageRole::System),
            "the request after the tool output must already be compacted"
        );
    }

    /// One `read_file` result of `bytes`, shaped like claw's JSON output.
    fn read_file_output(i: usize, bytes: usize) -> String {
        let head = format!(
            "{{\"type\":\"text\",\"file\":{{\"filePath\":\"/src/file{i}.rs\",\"content\":\""
        );
        let tail = format!("\",\"numLines\":1400,\"startLine\":1,\"totalLines\":1400}}}} END{i}");
        format!(
            "{head}{}{tail}",
            "fn x() {}\\n".repeat((bytes - head.len() - tail.len()) / 11)
        )
    }

    /// Answers the first call with a batch of `files` `read_file` calls
    /// (none: text) and every later call with text, reporting `prompt_tokens` as the prompt size;
    /// keeps every request.
    struct BatchReadApi {
        files: usize,
        prompt_tokens: u32,
        requests: Vec<ApiRequest>,
    }

    impl ApiClient for BatchReadApi {
        fn stream(&mut self, request: ApiRequest) -> Result<Vec<AssistantEvent>, RuntimeError> {
            self.requests.push(request);
            let usage = AssistantEvent::Usage(TokenUsage {
                input_tokens: self.prompt_tokens,
                output_tokens: 10,
                cache_creation_input_tokens: 0,
                cache_read_input_tokens: 0,
            });
            if self.requests.len() == 1 && self.files > 0 {
                let mut events = (0..self.files)
                    .map(|i| AssistantEvent::ToolUse {
                        id: format!("read-{i}"),
                        name: "read_file".to_string(),
                        input: format!("{{\"path\":\"file{i}.rs\"}}"),
                    })
                    .collect::<Vec<_>>();
                events.extend([usage, AssistantEvent::MessageStop]);
                return Ok(events);
            }
            Ok(vec![
                AssistantEvent::TextDelta("done".to_string()),
                usage,
                AssistantEvent::MessageStop,
            ])
        }
    }

    fn request_tokens(request: &ApiRequest) -> usize {
        estimate_messages_tokens(&request.messages)
            + request
                .system_prompt
                .iter()
                .map(|s| s.len() / 4)
                .sum::<usize>()
    }

    fn tool_outputs(request: &ApiRequest) -> Vec<&str> {
        request
            .messages
            .iter()
            .flat_map(|m| &m.blocks)
            .filter_map(|b| match b {
                ContentBlock::ToolResult { output, .. } => Some(output.as_str()),
                _ => None,
            })
            .collect()
    }

    fn batch_executor(files: usize, bytes: usize) -> StaticToolExecutor {
        let counter = Arc::new(AtomicUsize::new(0));
        StaticToolExecutor::new().register("read_file", move |_input| {
            let i = counter.fetch_add(1, Ordering::Relaxed);
            assert!(i < files, "extra read");
            Ok(read_file_output(i, bytes))
        })
    }

    /// Regression (F42-150, F42-Studio1 session 102): twelve ~58 KB
    /// `read_file` results in one batch sit inside compaction's preserved
    /// window, so compaction summarized one older message and the next
    /// request still carried ~175K estimated tokens (202,643 real) against
    /// a 140K limit. The fit now trims those results until the request is
    /// at the 70% target, and every one keeps its head and tail.
    #[test]
    fn trims_a_batch_of_tool_results_compaction_cannot_reach() {
        let mut session = Session::new();
        session.push_user_text("earlier question").expect("seed");
        session
            .push_message(crate::session::ConversationMessage::assistant(vec![
                ContentBlock::Text {
                    text: "earlier answer".to_string(),
                },
            ]))
            .expect("seed");
        let fits = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&fits);
        let mut runtime = ConversationRuntime::new(
            session,
            BatchReadApi {
                files: 12,
                prompt_tokens: 6_000,
                requests: Vec::new(),
            },
            batch_executor(12, 58_000),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["s".repeat(20_000)],
        )
        .with_auto_compaction_input_tokens_threshold(140_000)
        .with_context_fit_reporter(move |fit| seen.lock().unwrap().push(*fit));

        runtime
            .run_turn("read these twelve files", None)
            .expect("turn should succeed");

        let requests = &runtime.api_client_mut().requests;
        assert_eq!(requests.len(), 2);
        let next = &requests[1];
        let tokens = request_tokens(next);
        assert!(
            tokens < 140_000 * 70 / 100 + 5_000,
            "request after the batch is ~{tokens} tokens against a 140K limit"
        );
        assert_eq!(
            next.messages[0].role,
            MessageRole::System,
            "compacted first"
        );
        let outputs = tool_outputs(next);
        assert_eq!(outputs.len(), 12);
        for (i, output) in outputs.iter().enumerate() {
            assert!(
                output.contains("elided to fit the context window"),
                "result {i} not cut"
            );
            assert!(
                output.starts_with("{\"type\":\"text\""),
                "result {i} lost its head"
            );
            assert!(
                output.ends_with(&format!("END{i}")),
                "result {i} lost its tail"
            );
        }

        let fits = fits.lock().unwrap();
        assert_eq!(fits.len(), 1, "one fit, before the second call: {fits:?}");
        let fit = fits[0];
        assert!(fit.tokens_before > 140_000, "{fit:?}");
        assert!(fit.tokens_after <= 140_000 * 70 / 100, "{fit:?}");
        assert!(fit.fits());
        assert_eq!(fit.tool_results_trimmed, 12);
        assert!(fit.removed_message_count >= 1);
        assert!(fit.bytes_elided > 300_000, "{fit:?}");
        // The trimmed history is what the runtime keeps: the next turn's
        // requests share it instead of trimming again.
        assert!(tool_outputs(&ApiRequest {
            system_prompt: Vec::new(),
            messages: runtime.session().messages.clone(),
        })
        .iter()
        .all(|o| o.contains("elided to fit")));
    }

    /// A restarted cherryd rebuilds history from its log with each tool
    /// call as its own assistant message and every result in full. The same
    /// fit runs before the first request, so it lands under the limit.
    #[test]
    fn a_history_rebuilt_with_full_results_fits_on_its_first_request() {
        let mut session = Session::new();
        session
            .push_user_text("read these twelve files")
            .expect("seed");
        for i in 0..12 {
            session
                .push_message(crate::session::ConversationMessage::assistant(vec![
                    ContentBlock::ToolUse {
                        id: format!("read-{i}"),
                        name: "read_file".to_string(),
                        input: "{}".to_string(),
                    },
                ]))
                .expect("seed");
            session
                .push_message(crate::session::ConversationMessage::tool_result(
                    format!("read-{i}"),
                    "read_file",
                    read_file_output(i, 58_000),
                    false,
                ))
                .expect("seed");
        }
        let mut runtime = ConversationRuntime::new(
            session,
            BatchReadApi {
                files: 0,
                prompt_tokens: 6_000,
                requests: Vec::new(),
            },
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        )
        .with_auto_compaction_input_tokens_threshold(140_000);

        runtime.run_turn("what did they say?", None).expect("turn");

        let first = &runtime.api_client_mut().requests[0];
        let tokens = request_tokens(first);
        assert!(
            tokens < 140_000 * 70 / 100,
            "first request after restart: ~{tokens}"
        );
    }

    /// Trimming only runs over the threshold: below it, the history (and so
    /// the server's cached prefix) is left as it is.
    #[test]
    fn leaves_tool_results_whole_under_the_threshold() {
        let mut runtime = ConversationRuntime::new(
            Session::new(),
            BatchReadApi {
                files: 3,
                prompt_tokens: 2_000,
                requests: Vec::new(),
            },
            batch_executor(3, 58_000),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        )
        .with_auto_compaction_input_tokens_threshold(140_000);

        runtime.run_turn("read three", None).expect("turn");

        let outputs = tool_outputs(&runtime.api_client_mut().requests[1]);
        assert_eq!(outputs.len(), 3);
        assert!(outputs
            .iter()
            .all(|o| !o.contains("elided") && o.len() > 57_000));
    }

    /// The embedder's overflow recovery trims to the same target; nothing
    /// is trimmed when the projection is already there.
    #[test]
    fn trim_tool_results_to_fit_lands_on_the_target() {
        let mut session = Session::new();
        session.push_user_text("go").expect("seed");
        for i in 0..6 {
            session
                .push_message(crate::session::ConversationMessage::tool_result(
                    format!("t{i}"),
                    "read_file",
                    read_file_output(i, 58_000),
                    false,
                ))
                .expect("seed");
        }
        let mut runtime = ConversationRuntime::new(
            session,
            BatchReadApi {
                files: 0,
                prompt_tokens: 1,
                requests: Vec::new(),
            },
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            Vec::new(),
        )
        .with_auto_compaction_input_tokens_threshold(60_000);

        let fit = runtime.trim_tool_results_to_fit().expect("over the target");
        assert!(fit.tokens_before > 80_000);
        assert!(fit.tokens_after <= 42_000, "{fit:?}");
        assert_eq!(fit.tool_results_trimmed, 6);
        assert_eq!(
            runtime.trim_tool_results_to_fit(),
            None,
            "already at the target"
        );
    }

    #[test]
    fn projected_context_adds_only_what_was_appended_since_the_reported_call() {
        let mut session = Session::new();
        session.push_user_text("a".repeat(400)).expect("seed");
        session.push_user_text("b".repeat(4_000)).expect("seed");
        let baseline = ContextBaseline {
            prompt_tokens: 10_000,
            message_count: 1,
            compaction_count: 0,
        };

        // The reported prompt covers message 0; message 1 (~1k) is new.
        assert_eq!(
            projected_context_tokens(Some(baseline), &session, 0),
            10_000 + estimate_messages_tokens(&session.messages[1..]) as u64
        );
        // No call has reported yet: estimate everything, the system prompt
        // and tool schemas (`overhead`) included.
        assert_eq!(
            projected_context_tokens(None, &session, 3_000),
            estimate_session_tokens(&session) as u64 + 3_000
        );
        // A reported prompt already counts them.
        assert_eq!(
            projected_context_tokens(Some(baseline), &session, 3_000),
            10_000 + estimate_messages_tokens(&session.messages[1..]) as u64
        );
        // The history was rewritten under the baseline (fewer messages, or a
        // compaction recorded since): the reported number no longer applies.
        let shrunk = ContextBaseline {
            message_count: 5,
            ..baseline
        };
        assert_eq!(
            projected_context_tokens(Some(shrunk), &session, 0),
            estimate_session_tokens(&session) as u64
        );
        session.record_compaction("summary", 1);
        assert_eq!(
            projected_context_tokens(Some(baseline), &session, 0),
            estimate_session_tokens(&session) as u64
        );
    }

    #[test]
    fn skips_auto_compaction_below_threshold() {
        struct SimpleApi;
        impl ApiClient for SimpleApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Ok(vec![
                    AssistantEvent::TextDelta("done".to_string()),
                    AssistantEvent::Usage(TokenUsage {
                        input_tokens: 99_999,
                        output_tokens: 4,
                        cache_creation_input_tokens: 0,
                        cache_read_input_tokens: 0,
                    }),
                    AssistantEvent::MessageStop,
                ])
            }
        }

        let mut runtime = ConversationRuntime::new(
            Session::new(),
            SimpleApi,
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        )
        .with_auto_compaction_input_tokens_threshold(100_000);

        let summary = runtime
            .run_turn("trigger", None)
            .expect("turn should succeed");
        assert_eq!(summary.auto_compaction, None);
        assert_eq!(runtime.session().messages.len(), 2);
    }

    #[test]
    fn auto_compaction_threshold_is_settable_on_a_live_runtime() {
        let mut runtime = ConversationRuntime::new(
            Session::new(),
            ScriptedApiClient { call_count: 0 },
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        )
        .with_auto_compaction_input_tokens_threshold(100_000);
        assert_eq!(runtime.auto_compaction_input_tokens_threshold, 100_000);
        runtime.set_auto_compaction_input_tokens_threshold(50_000);
        assert_eq!(runtime.auto_compaction_input_tokens_threshold, 50_000);
    }

    #[test]
    fn auto_compaction_threshold_defaults_and_parses_values() {
        assert_eq!(
            parse_auto_compaction_threshold(None),
            DEFAULT_AUTO_COMPACTION_INPUT_TOKENS_THRESHOLD
        );
        assert_eq!(parse_auto_compaction_threshold(Some("4321")), 4321);
        assert_eq!(
            parse_auto_compaction_threshold(Some("0")),
            DEFAULT_AUTO_COMPACTION_INPUT_TOKENS_THRESHOLD
        );
        assert_eq!(
            parse_auto_compaction_threshold(Some("not-a-number")),
            DEFAULT_AUTO_COMPACTION_INPUT_TOKENS_THRESHOLD
        );
    }

    #[test]
    fn compaction_health_probe_blocks_turn_when_tool_executor_is_broken() {
        struct SimpleApi;
        impl ApiClient for SimpleApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                panic!("API should not run when health probe fails");
            }
        }

        let mut session = Session::new();
        session.record_compaction("summarized earlier work", 4);
        session
            .push_user_text("previous message")
            .expect("message should append");

        let tool_executor = StaticToolExecutor::new().register("glob_search", |_input| {
            Err(ToolError::new("transport unavailable"))
        });
        let mut runtime = ConversationRuntime::new(
            session,
            SimpleApi,
            tool_executor,
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        );

        let error = runtime
            .run_turn("trigger", None)
            .expect_err("health probe failure should abort the turn");
        assert!(
            error
                .to_string()
                .contains("Session health probe failed after compaction"),
            "unexpected error: {error}"
        );
        assert!(
            error.to_string().contains("transport unavailable"),
            "expected underlying probe error: {error}"
        );
    }

    #[test]
    fn compaction_health_probe_skips_empty_compacted_session() {
        struct SimpleApi;
        impl ApiClient for SimpleApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Ok(vec![
                    AssistantEvent::TextDelta("done".to_string()),
                    AssistantEvent::MessageStop,
                ])
            }
        }

        let mut session = Session::new();
        session.record_compaction("fresh summary", 2);

        let tool_executor = StaticToolExecutor::new().register("glob_search", |_input| {
            Err(ToolError::new(
                "glob_search should not run for an empty compacted session",
            ))
        });
        let mut runtime = ConversationRuntime::new(
            session,
            SimpleApi,
            tool_executor,
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        );

        let summary = runtime
            .run_turn("trigger", None)
            .expect("empty compacted session should not fail health probe");
        assert_eq!(summary.auto_compaction, None);
        assert_eq!(runtime.session().messages.len(), 2);
    }

    #[test]
    fn build_assistant_message_requires_message_stop_event() {
        // given
        let events = vec![AssistantEvent::TextDelta("hello".to_string())];

        // when
        let error = build_assistant_message(events)
            .expect_err("assistant messages should require a stop event");

        // then
        assert!(error
            .to_string()
            .contains("assistant stream ended without a message stop event"));
    }

    #[test]
    fn build_assistant_message_requires_content() {
        // given
        let events = vec![AssistantEvent::MessageStop];

        // when
        let error =
            build_assistant_message(events).expect_err("assistant messages should require content");

        // then
        assert!(error
            .to_string()
            .contains("assistant stream produced no content"));
    }

    #[test]
    fn build_assistant_message_places_thinking_block_before_text_and_tool_use() {
        // given
        let events = vec![
            AssistantEvent::Thinking {
                thinking: "pondering".to_string(),
                signature: Some("sig".to_string()),
            },
            AssistantEvent::TextDelta("hello".to_string()),
            AssistantEvent::ToolUse {
                id: "tool-1".to_string(),
                name: "echo".to_string(),
                input: "payload".to_string(),
            },
            AssistantEvent::MessageStop,
        ];

        // when
        let (message, _, _) = build_assistant_message(events)
            .expect("assistant message should preserve thinking, text, and tool blocks");

        // then
        assert_eq!(
            message.blocks,
            vec![
                ContentBlock::Thinking {
                    thinking: "pondering".to_string(),
                    signature: Some("sig".to_string()),
                },
                ContentBlock::Text {
                    text: "hello".to_string(),
                },
                ContentBlock::ToolUse {
                    id: "tool-1".to_string(),
                    name: "echo".to_string(),
                    input: "payload".to_string(),
                },
            ]
        );
    }

    #[test]
    fn static_tool_executor_rejects_unknown_tools() {
        // given
        let mut executor = StaticToolExecutor::new();

        // when
        let error = executor
            .execute("missing", "{}")
            .expect_err("unregistered tools should fail");

        // then
        assert_eq!(error.to_string(), "unknown tool: missing");
    }

    #[test]
    fn run_turn_errors_when_max_iterations_is_exceeded() {
        struct LoopingApi;

        impl ApiClient for LoopingApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Ok(vec![
                    AssistantEvent::ToolUse {
                        id: "tool-1".to_string(),
                        name: "echo".to_string(),
                        input: "payload".to_string(),
                    },
                    AssistantEvent::MessageStop,
                ])
            }
        }

        // given
        let mut runtime = ConversationRuntime::new(
            Session::new(),
            LoopingApi,
            StaticToolExecutor::new().register("echo", |input| Ok(input.to_string())),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        )
        .with_max_iterations(1);

        // when
        let error = runtime
            .run_turn("loop", None)
            .expect_err("conversation loop should stop after the configured limit");

        // then
        assert!(error
            .to_string()
            .contains("conversation loop exceeded the maximum number of iterations"));
    }

    #[test]
    fn run_turn_propagates_api_errors() {
        struct FailingApi;

        impl ApiClient for FailingApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Err(RuntimeError::new("upstream failed"))
            }
        }

        // given
        let mut runtime = ConversationRuntime::new(
            Session::new(),
            FailingApi,
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        );

        // when
        let error = runtime
            .run_turn("hello", None)
            .expect_err("API failures should propagate");

        // then
        assert_eq!(error.to_string(), "upstream failed");
    }

    /// The canary is meant to fire once after a compaction. It used to be
    /// gated on `session.compaction.is_some()`, which is sticky — set by
    /// `record_compaction`, never cleared, and restored from the persisted
    /// session — so every turn for the rest of the session's life paid for
    /// a filesystem walk.
    #[test]
    fn health_probe_runs_once_per_compaction_not_every_turn() {
        struct QuietApi;

        impl ApiClient for QuietApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Ok(vec![
                    AssistantEvent::TextDelta("ok".to_string()),
                    AssistantEvent::MessageStop,
                ])
            }
        }

        // given a session that has already been compacted
        let mut session = Session::new();
        session
            .push_user_text("earlier turn")
            .expect("seed message accepted");
        session.record_compaction("summary", 1);

        let probes = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&probes);
        let executor = StaticToolExecutor::new().register("glob_search", move |_input: &str| {
            counter.fetch_add(1, Ordering::SeqCst);
            Ok("{\"filenames\":[]}".to_string())
        });

        let mut runtime = ConversationRuntime::new(
            session,
            QuietApi,
            executor,
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        );

        // when three turns run
        for _ in 0..3 {
            runtime.run_turn("hello", None).expect("turn succeeds");
        }

        // then the canary fired only on the first
        assert_eq!(
            probes.load(Ordering::SeqCst),
            1,
            "probe should be consumed by the first turn after compaction"
        );
    }

    /// An embedder that turns the canary off never sees its tool call, even
    /// on the first turn after a compaction (F42-120).
    #[test]
    fn disabled_health_probe_never_reaches_the_tool_executor() {
        struct QuietApi;

        impl ApiClient for QuietApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Ok(vec![
                    AssistantEvent::TextDelta("ok".to_string()),
                    AssistantEvent::MessageStop,
                ])
            }
        }

        let mut session = Session::new();
        session
            .push_user_text("earlier turn")
            .expect("seed message accepted");
        session.record_compaction("summary", 1);
        let executor = StaticToolExecutor::new().register("glob_search", |_input: &str| {
            panic!("the disabled probe must not run glob_search")
        });

        let mut runtime = ConversationRuntime::new(
            session,
            QuietApi,
            executor,
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        )
        .with_session_health_probe(false);

        runtime.run_turn("hello", None).expect("turn succeeds");
    }

    /// A configured root must reach `glob_search` as an explicit `path`,
    /// so the walk is bounded instead of defaulting to the process cwd.
    #[test]
    fn health_probe_scopes_the_walk_to_the_configured_root() {
        struct QuietApi;

        impl ApiClient for QuietApi {
            fn stream(
                &mut self,
                _request: ApiRequest,
            ) -> Result<Vec<AssistantEvent>, RuntimeError> {
                Ok(vec![
                    AssistantEvent::TextDelta("ok".to_string()),
                    AssistantEvent::MessageStop,
                ])
            }
        }

        // given
        let mut session = Session::new();
        session
            .push_user_text("earlier turn")
            .expect("seed message accepted");
        session.record_compaction("summary", 1);

        let seen = Arc::new(Mutex::new(Vec::new()));
        let recorder = Arc::clone(&seen);
        let executor = StaticToolExecutor::new().register("glob_search", move |input: &str| {
            recorder
                .lock()
                .expect("probe input recorded")
                .push(input.to_string());
            Ok("{\"filenames\":[]}".to_string())
        });

        let mut runtime = ConversationRuntime::new(
            session,
            QuietApi,
            executor,
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["system".to_string()],
        )
        .with_health_probe_root("/home/someone/project");

        // when
        runtime.run_turn("hello", None).expect("turn succeeds");

        // then
        let recorded = seen.lock().expect("probe input readable");
        assert_eq!(recorded.len(), 1);
        assert!(
            recorded[0].contains(r#""path": "/home/someone/project""#),
            "probe should carry an explicit path, got: {}",
            recorded[0]
        );
    }

    /// Replies "ok" and reports no usage, so the runtime never gets a
    /// baseline and every projection is the fallback estimate.
    struct NoUsageApi {
        calls: usize,
    }

    impl ApiClient for NoUsageApi {
        fn stream(&mut self, _request: ApiRequest) -> Result<Vec<AssistantEvent>, RuntimeError> {
            self.calls += 1;
            Ok(vec![
                AssistantEvent::TextDelta("ok".to_string()),
                AssistantEvent::MessageStop,
            ])
        }
    }

    fn seeded_history(messages: usize, chars_each: usize) -> Session {
        let mut session = Session::new();
        for i in 0..messages {
            if i % 2 == 0 {
                session
                    .push_user_text("u".repeat(chars_each))
                    .expect("seed");
            } else {
                session
                    .push_message(crate::session::ConversationMessage::assistant(vec![
                        ContentBlock::Text {
                            text: "a".repeat(chars_each),
                        },
                    ]))
                    .expect("seed");
            }
        }
        session
    }

    // F42-129: with no reported prompt to anchor on (a fresh or rehydrated
    // session, or right after a compaction), the trigger estimates the
    // request. The request carries the system prompt as well as the
    // history, so the estimate must count it: here the history alone
    // (~6k) is under the 10k threshold, history plus system prompt (~11k)
    // is not.
    #[test]
    fn fallback_projection_counts_the_system_prompt() {
        let mut runtime = ConversationRuntime::new(
            seeded_history(6, 4_000),
            NoUsageApi { calls: 0 },
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["s".repeat(12_000), "t".repeat(8_000)],
        )
        .with_auto_compaction_input_tokens_threshold(10_000);
        assert!(runtime.estimated_tokens() < 10_000);

        let summary = runtime.run_turn("next", None).expect("turn");
        assert!(
            summary.auto_compaction.is_some(),
            "history + system prompt is over the threshold, so the call compacts first"
        );
    }

    #[test]
    fn fallback_projection_counts_tool_schemas() {
        let runtime = |tool_schema_tokens| {
            ConversationRuntime::new(
                seeded_history(6, 4_000),
                NoUsageApi { calls: 0 },
                StaticToolExecutor::new(),
                PermissionPolicy::new(PermissionMode::DangerFullAccess),
                vec!["s".repeat(400)],
            )
            .with_auto_compaction_input_tokens_threshold(10_000)
            .with_tool_schema_tokens(tool_schema_tokens)
        };
        let mut without = runtime(0);
        assert!(without
            .run_turn("next", None)
            .expect("turn")
            .auto_compaction
            .is_none());
        let mut with = runtime(5_000);
        assert!(with
            .run_turn("next", None)
            .expect("turn")
            .auto_compaction
            .is_some());
    }

    // F42-129: `/context` reports the whole request, not just the history.
    #[test]
    fn estimated_context_tokens_adds_system_prompt_and_tool_schemas() {
        let runtime = ConversationRuntime::new(
            seeded_history(2, 400),
            NoUsageApi { calls: 0 },
            StaticToolExecutor::new(),
            PermissionPolicy::new(PermissionMode::DangerFullAccess),
            vec!["b".repeat(8_000), "p".repeat(4_000), "i".repeat(400)],
        )
        .with_tool_schema_tokens(3_000);
        assert_eq!(runtime.estimated_tokens(), 2 * 101);
        assert_eq!(runtime.system_prompt_tokens(), 2_001 + 1_001 + 101);
        assert_eq!(runtime.tool_schema_tokens(), 3_000);
        assert_eq!(
            runtime.estimated_context_tokens(),
            2 * 101 + 2_001 + 1_001 + 101 + 3_000
        );
    }
}
