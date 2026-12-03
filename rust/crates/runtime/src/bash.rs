use std::env;
use std::io;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::io::AsyncReadExt;
use tokio::process::Command as TokioCommand;
use tokio::runtime::Builder;
use tokio::time::timeout;

use crate::lane_events::{LaneEvent, ShipMergeMethod, ShipProvenance};
use crate::sandbox::{
    build_linux_sandbox_command, resolve_sandbox_status_for_request, FilesystemIsolationMode,
    SandboxConfig, SandboxStatus,
};
use crate::ConfigLoader;

/// Input schema for the built-in bash execution tool.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BashCommandInput {
    pub command: String,
    pub timeout: Option<u64>,
    pub description: Option<String>,
    #[serde(rename = "run_in_background")]
    pub run_in_background: Option<bool>,
    #[serde(rename = "dangerouslyDisableSandbox")]
    pub dangerously_disable_sandbox: Option<bool>,
    #[serde(rename = "namespaceRestrictions")]
    pub namespace_restrictions: Option<bool>,
    #[serde(rename = "isolateNetwork")]
    pub isolate_network: Option<bool>,
    #[serde(rename = "filesystemMode")]
    pub filesystem_mode: Option<FilesystemIsolationMode>,
    #[serde(rename = "allowedMounts")]
    pub allowed_mounts: Option<Vec<String>>,
}

/// Output returned from a bash tool invocation.
///
/// Why: this JSON is what the model reads after every bash call, so its
/// size is context spent per call. `None` fields are omitted rather than
/// sent as `null`, and the sandbox is a one-line summary rather than the
/// full `SandboxStatus` (about 1,040 bytes per trivial call became about
/// 120; claw-code 76b1ced). `stdout`, `stderr` and `interrupted` are
/// always present: readers (cherry TUI, cherry-web, `compact.rs` stubs)
/// key on them. Serialize with compact `serde_json::to_string` (see
/// `tools::run_bash`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BashCommandOutput {
    pub stdout: String,
    pub stderr: String,
    #[serde(rename = "rawOutputPath", skip_serializing_if = "Option::is_none")]
    pub raw_output_path: Option<String>,
    pub interrupted: bool,
    #[serde(rename = "isImage", skip_serializing_if = "Option::is_none")]
    pub is_image: Option<bool>,
    #[serde(rename = "backgroundTaskId", skip_serializing_if = "Option::is_none")]
    pub background_task_id: Option<String>,
    #[serde(rename = "backgroundedByUser", skip_serializing_if = "Option::is_none")]
    pub backgrounded_by_user: Option<bool>,
    #[serde(
        rename = "assistantAutoBackgrounded",
        skip_serializing_if = "Option::is_none"
    )]
    pub assistant_auto_backgrounded: Option<bool>,
    #[serde(
        rename = "dangerouslyDisableSandbox",
        skip_serializing_if = "Option::is_none"
    )]
    pub dangerously_disable_sandbox: Option<bool>,
    #[serde(
        rename = "returnCodeInterpretation",
        skip_serializing_if = "Option::is_none"
    )]
    pub return_code_interpretation: Option<String>,
    #[serde(rename = "noOutputExpected", skip_serializing_if = "Option::is_none")]
    pub no_output_expected: Option<bool>,
    #[serde(rename = "structuredContent", skip_serializing_if = "Option::is_none")]
    pub structured_content: Option<Vec<serde_json::Value>>,
    #[serde(
        rename = "persistedOutputPath",
        skip_serializing_if = "Option::is_none"
    )]
    pub persisted_output_path: Option<String>,
    #[serde(
        rename = "persistedOutputSize",
        skip_serializing_if = "Option::is_none"
    )]
    pub persisted_output_size: Option<u64>,
    /// Serialized as `"sandbox": "<one line>"` (`SandboxStatus::summary_line`),
    /// omitted when the sandbox changed nothing about how the command ran.
    /// Why: keep it, not drop it. With the sandbox on (claw's default, and
    /// cherryd does not turn it off) every command runs with `HOME` and
    /// `TMPDIR` remapped into the working directory, so `~/x` and `gh`/git
    /// credentials silently resolve elsewhere; this line is the model's
    /// only clue. The full status stays on the struct for Rust callers but
    /// is not read back from JSON (`skip_deserializing`).
    #[serde(
        rename = "sandbox",
        serialize_with = "serialize_sandbox_summary",
        skip_serializing_if = "sandbox_summary_is_empty",
        skip_deserializing
    )]
    pub sandbox_status: Option<SandboxStatus>,
}

#[allow(clippy::ref_option)] // serde's `serialize_with` passes `&Option<T>`.
fn serialize_sandbox_summary<S: serde::Serializer>(
    status: &Option<SandboxStatus>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match status.as_ref().and_then(SandboxStatus::summary_line) {
        Some(line) => serializer.serialize_str(&line),
        None => serializer.serialize_none(),
    }
}

#[allow(clippy::ref_option)]
fn sandbox_summary_is_empty(status: &Option<SandboxStatus>) -> bool {
    status
        .as_ref()
        .and_then(SandboxStatus::summary_line)
        .is_none()
}

/// Extra variables a host lets through to bash, comma-separated: exact
/// names or `PREFIX*`. `*` alone passes the whole environment (the old
/// behaviour, an escape hatch). cherryd sets it from `[model]
/// bash_env_allow`.
const ENV_ALLOW_VAR: &str = "CLAW_BASH_ENV_ALLOW";

/// What a command the model runs inherits from the host process: enough
/// for a shell, a locale and the usual toolchain locators, nothing else.
///
/// Why: an allowlist, not a denylist of secret names. The daemon's env
/// holds whatever its launcher put there (a systemd `EnvironmentFile`,
/// launchd variables, a parent shell's `GITHUB_TOKEN`, `HF_TOKEN`,
/// `AWS_*`), and a denylist misses every credential nobody thought to
/// list. `SSH_AUTH_SOCK` is passed so `git` over ssh keeps working with
/// the sandbox off; it is a socket path, not a key. The sandbox's own
/// `HOME`/`TMPDIR` remap and the Linux launcher's variables are applied
/// after this filter, so they always win. Anything a host needs beyond
/// this list goes in `CLAW_BASH_ENV_ALLOW`, not here. Tested by
/// `bash::tests::ambient_env_is_not_passed_to_bash`.
const DEFAULT_ENV_ALLOW: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TMPDIR",
    "TERM",
    "COLORTERM",
    "LANG",
    "LANGUAGE",
    "LC_*",
    "TZ",
    "SSH_AUTH_SOCK",
    "XDG_RUNTIME_DIR",
    "__CF_USER_TEXT_ENCODING",
    "CARGO_HOME",
    "RUSTUP_HOME",
    "GOPATH",
    "GOROOT",
    "NVM_DIR",
    "PYENV_ROOT",
];

fn env_name_allowed(name: &str, extra: &[&str]) -> bool {
    DEFAULT_ENV_ALLOW
        .iter()
        .chain(extra.iter())
        .any(|pattern| match pattern.strip_suffix('*') {
            Some(prefix) => name.starts_with(prefix),
            None => name == *pattern,
        })
}

/// The filtered environment for a bash child, or `None` when the host
/// opted back into full inheritance with `CLAW_BASH_ENV_ALLOW=*`.
fn passthrough_env() -> Option<Vec<(std::ffi::OsString, std::ffi::OsString)>> {
    let raw = env::var(ENV_ALLOW_VAR).unwrap_or_default();
    let extra: Vec<&str> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if extra.contains(&"*") {
        return None;
    }
    Some(
        env::vars_os()
            .filter(|(name, _)| name.to_str().is_some_and(|n| env_name_allowed(n, &extra)))
            .collect(),
    )
}

thread_local! {
    /// The cancel flag [`with_bash_cancel`] installed for this thread.
    static CANCEL: std::cell::RefCell<Option<Arc<AtomicBool>>> =
        const { std::cell::RefCell::new(None) };
}

/// Run `f` with `flag` as the cancel flag of every [`execute_bash`] call it
/// makes on this thread: once the flag reads true, a running command's
/// whole process group is killed and the call returns at once with
/// `interrupted: true` and `returnCodeInterpretation: "cancelled"`; a
/// command not yet started does not start.
///
/// Why: a thread-local, not a parameter. Hosts reach bash through
/// `tools::GlobalToolRegistry::execute(name, input)`, whose signature
/// carries no per-call context and is shared by every tool, so a host
/// (cherryd's `ClawToolExecutor`) wraps that call instead. `execute_bash`
/// runs entirely on the calling thread (its own current-thread runtime),
/// so the flag it reads is the one installed here.
pub fn with_bash_cancel<R>(flag: Arc<AtomicBool>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Arc<AtomicBool>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let prev = self.0.take();
            CANCEL.with(|c| *c.borrow_mut() = prev);
        }
    }
    let _restore = Restore(CANCEL.with(|c| c.borrow_mut().replace(flag)));
    f()
}

fn current_cancel() -> Option<Arc<AtomicBool>> {
    CANCEL.with(|c| c.borrow().clone())
}

/// Executes a shell command with the requested sandbox settings.
/// A shell `timeout` below this is read as seconds, not milliseconds.
pub const TIMEOUT_SECONDS_BELOW: u64 = 1_000;

/// A shell tool's `timeout` in milliseconds.
///
/// Why: the schema's unit is milliseconds, but local models send seconds:
/// Qwen3.8-27B sent `timeout: 900` for `cargo test`, meaning 15 minutes,
/// and the command was killed after 900 ms (F42-157, 2026-12-02). Values
/// under a second are read as seconds rather than rejected. A rejection
/// costs a turn to recover from, and a command that only gets 900 ms is
/// almost never what anyone meant. A deliberate sub-second value just runs
/// longer, and Stop still kills it. Hosts that cap the timeout (cherryd's
/// `normalize_bash_timeout`) call this before capping. Tested by
/// `tests::small_timeouts_are_read_as_seconds`.
#[must_use]
pub fn timeout_ms(timeout: u64) -> u64 {
    if timeout < TIMEOUT_SECONDS_BELOW {
        timeout.saturating_mul(1_000)
    } else {
        timeout
    }
}

pub fn execute_bash(mut input: BashCommandInput) -> io::Result<BashCommandOutput> {
    input.timeout = input.timeout.map(timeout_ms);
    let cwd = env::current_dir()?;
    let sandbox_status = sandbox_status_for_input(&input, &cwd);
    let cancel = current_cancel();

    if cancel.as_deref().is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Ok(stopped_output(
            &input,
            sandbox_status,
            Stopped::CancelledBeforeStart,
            Vec::new(),
            Vec::new(),
        ));
    }

    if input.run_in_background.unwrap_or(false) {
        let mut child = prepare_command(&input.command, &cwd, &sandbox_status, false);
        let mut child = child
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        let pid = child.id();
        // Why: a `std::process::Child` that is dropped is never waited on,
        // so every background command became a zombie of the host once it
        // exited (three `<defunct>` children of cherryd seen on
        // 2026-12-01). A detached thread owns the child and reaps it
        // whenever it exits; a tokio task would die with this call's
        // runtime. The command is meant to outlive the call, so it is not
        // killed. If the thread cannot start, the command still runs and
        // only the reap is lost. Tested by
        // `kill_tests::background_command_is_reaped_when_it_exits`.
        let _ = std::thread::Builder::new()
            .name(format!("bash-bg-reaper-{pid}"))
            .spawn(move || {
                let _ = child.wait();
            });

        return Ok(BashCommandOutput {
            stdout: String::new(),
            stderr: String::new(),
            raw_output_path: None,
            interrupted: false,
            is_image: None,
            background_task_id: Some(pid.to_string()),
            backgrounded_by_user: Some(false),
            assistant_auto_backgrounded: Some(false),
            dangerously_disable_sandbox: input.dangerously_disable_sandbox,
            return_code_interpretation: None,
            no_output_expected: Some(true),
            structured_content: None,
            persisted_output_path: None,
            persisted_output_size: None,
            sandbox_status: Some(sandbox_status),
        });
    }

    let runtime = Builder::new_current_thread().enable_all().build()?;
    runtime.block_on(execute_bash_async(input, sandbox_status, cwd, cancel))
}

/// Detect git push to main and emit ship provenance event
fn detect_and_emit_ship_prepared(command: &str) {
    let trimmed = command.trim();
    // Simple detection: git push with main/master
    if trimmed.contains("git push") && (trimmed.contains("main") || trimmed.contains("master")) {
        // Emit ship.prepared event
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        let provenance = ShipProvenance {
            source_branch: get_current_branch().unwrap_or_else(|| "unknown".to_string()),
            base_commit: get_head_commit().unwrap_or_default(),
            commit_count: 0, // Would need to calculate from range
            commit_range: "unknown..HEAD".to_string(),
            merge_method: ShipMergeMethod::DirectPush,
            actor: get_git_actor().unwrap_or_else(|| "unknown".to_string()),
            pr_number: None,
        };
        let _event = LaneEvent::ship_prepared(format!("{now}"), &provenance);
        // Log to stderr as interim routing before event stream integration
        eprintln!(
            "[ship.prepared] branch={} -> main, commits={}, actor={}",
            provenance.source_branch, provenance.commit_count, provenance.actor
        );
    }
}

fn get_current_branch() -> Option<String> {
    let output = Command::new("git")
        .args(["branch", "--show-current"])
        .output()
        .ok()?;
    if output.status.success() {
        Some(String::from_utf8_lossy(&output.stdout).trim().to_string())
    } else {
        None
    }
}

fn get_head_commit() -> Option<String> {
    let output = Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()?;
    if output.status.success() {
        Some(String::from_utf8_lossy(&output.stdout).trim().to_string())
    } else {
        None
    }
}

fn get_git_actor() -> Option<String> {
    let name = Command::new("git")
        .args(["config", "user.name"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())?;
    Some(name)
}

/// Why a foreground command ended early.
#[derive(Clone, Copy)]
enum Stopped {
    Timeout(u64),
    Cancelled,
    CancelledBeforeStart,
}

/// How often a running command checks its cancel flag. The flag is a plain
/// `AtomicBool` the host sets from another thread, so it is polled.
const CANCEL_POLL: Duration = Duration::from_millis(50);

/// After the process group is killed, how long to wait for the output
/// pipes to close. A descendant that left the group (`setsid`, a daemon)
/// can hold them open forever; its output is dropped, not waited for.
const DRAIN_AFTER_KILL: Duration = Duration::from_millis(500);

/// Kills a foreground command's process group (SIGKILL) when dropped,
/// unless disarmed after the command finished on its own.
///
/// Why: the command runs as `sh -lc`, which forks every pipeline stage and
/// `&` job; killing only the shell's pid left `sleep`, `tail -f` or a
/// build running forever after a timeout. Each command is spawned as the
/// leader of its own process group (`process_group(0)`), so one `killpg`
/// reaches every descendant that did not start its own session. The kill
/// is sent before the leader is reaped, so the group id cannot have been
/// reused. A command that finishes normally is left alone, together with
/// anything it deliberately left running (`server > log 2>&1 &`); the
/// guard also covers this future being dropped mid-command. In its own
/// group the command no longer gets a terminal's Ctrl-C directly; hosts
/// stop it through [`with_bash_cancel`] instead. Tested by
/// `kill_tests::*`.
struct GroupKiller {
    pgid: Option<u32>,
}

impl GroupKiller {
    fn kill(&mut self) {
        let pgid = self.pgid.take();
        #[cfg(unix)]
        if let Some(pgid) = pgid
            .and_then(|id| i32::try_from(id).ok())
            .and_then(rustix::process::Pid::from_raw)
        {
            let _ = rustix::process::kill_process_group(pgid, rustix::process::Signal::KILL);
        }
        #[cfg(not(unix))]
        let _ = pgid;
    }

    fn disarm(&mut self) {
        self.pgid = None;
    }
}

impl Drop for GroupKiller {
    fn drop(&mut self) {
        self.kill();
    }
}

async fn read_all<R: tokio::io::AsyncRead + Unpin>(pipe: Option<R>) -> Vec<u8> {
    let mut buf = Vec::new();
    if let Some(mut pipe) = pipe {
        let _ = pipe.read_to_end(&mut buf).await;
    }
    buf
}

async fn wait_cancelled(cancel: Option<&AtomicBool>) {
    match cancel {
        Some(flag) => {
            while !flag.load(Ordering::Relaxed) {
                tokio::time::sleep(CANCEL_POLL).await;
            }
        }
        None => std::future::pending().await,
    }
}

async fn wait_timeout(timeout_ms: Option<u64>) -> u64 {
    match timeout_ms {
        Some(ms) => {
            tokio::time::sleep(Duration::from_millis(ms)).await;
            ms
        }
        None => std::future::pending().await,
    }
}

async fn execute_bash_async(
    input: BashCommandInput,
    sandbox_status: SandboxStatus,
    cwd: std::path::PathBuf,
    cancel: Option<Arc<AtomicBool>>,
) -> io::Result<BashCommandOutput> {
    // Detect and emit ship provenance for git push operations
    detect_and_emit_ship_prepared(&input.command);

    let mut command = prepare_tokio_command(&input.command, &cwd, &sandbox_status, true);
    command
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    command.process_group(0);

    let mut child = command.spawn()?;
    let mut group = GroupKiller { pgid: child.id() };
    let mut stdout_task = tokio::spawn(read_all(child.stdout.take()));
    let mut stderr_task = tokio::spawn(read_all(child.stderr.take()));

    let finished = tokio::select! {
        done = async {
            let status = child.wait().await;
            let stdout = (&mut stdout_task).await.unwrap_or_default();
            let stderr = (&mut stderr_task).await.unwrap_or_default();
            (status, stdout, stderr)
        } => Ok(done),
        ms = wait_timeout(input.timeout) => Err(Stopped::Timeout(ms)),
        () = wait_cancelled(cancel.as_deref()) => Err(Stopped::Cancelled),
    };

    let (status, stdout, stderr) = match finished {
        Ok((status, stdout, stderr)) => {
            group.disarm();
            (status?, stdout, stderr)
        }
        Err(why) => {
            group.kill();
            // Reap the shell now (SIGKILL makes this immediate) so it never
            // lingers as a zombie of the host; `start_kill` covers platforms
            // without process groups.
            let _ = child.start_kill();
            let _ = child.wait().await;
            let stdout = match timeout(DRAIN_AFTER_KILL, &mut stdout_task).await {
                Ok(Ok(bytes)) => bytes,
                _ => Vec::new(),
            };
            let stderr = match timeout(DRAIN_AFTER_KILL, &mut stderr_task).await {
                Ok(Ok(bytes)) => bytes,
                _ => Vec::new(),
            };
            stdout_task.abort();
            stderr_task.abort();
            return Ok(stopped_output(&input, sandbox_status, why, stdout, stderr));
        }
    };

    let stdout = truncate_output(&String::from_utf8_lossy(&stdout));
    let stderr = truncate_output(&String::from_utf8_lossy(&stderr));
    let no_output_expected = Some(stdout.trim().is_empty() && stderr.trim().is_empty());
    let return_code_interpretation = status.code().and_then(|code| {
        if code == 0 {
            None
        } else {
            Some(format!("exit_code:{code}"))
        }
    });

    Ok(BashCommandOutput {
        stdout,
        stderr,
        raw_output_path: None,
        interrupted: false,
        is_image: None,
        background_task_id: None,
        backgrounded_by_user: None,
        assistant_auto_backgrounded: None,
        dangerously_disable_sandbox: input.dangerously_disable_sandbox,
        return_code_interpretation,
        no_output_expected,
        structured_content: None,
        persisted_output_path: None,
        persisted_output_size: None,
        sandbox_status: Some(sandbox_status),
    })
}

/// The result of a command that was timed out or cancelled: whatever it
/// printed before it was killed, then a line saying why.
fn stopped_output(
    input: &BashCommandInput,
    sandbox_status: SandboxStatus,
    why: Stopped,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
) -> BashCommandOutput {
    let (note, interpretation) = match why {
        Stopped::Timeout(ms) => (
            format!("Command exceeded timeout of {ms} ms and was killed"),
            "timeout",
        ),
        Stopped::Cancelled => (
            String::from("Command cancelled (turn stopped) and was killed"),
            "cancelled",
        ),
        Stopped::CancelledBeforeStart => (
            String::from("Command not run: the turn was cancelled"),
            "cancelled",
        ),
    };
    let stdout = truncate_output(&String::from_utf8_lossy(&stdout));
    let mut stderr = String::from_utf8_lossy(&stderr).into_owned();
    if !stderr.is_empty() && !stderr.ends_with('\n') {
        stderr.push('\n');
    }
    stderr.push_str(&note);
    BashCommandOutput {
        no_output_expected: Some(stdout.trim().is_empty()),
        stdout,
        stderr: truncate_output(&stderr),
        raw_output_path: None,
        interrupted: true,
        is_image: None,
        background_task_id: None,
        backgrounded_by_user: None,
        assistant_auto_backgrounded: None,
        dangerously_disable_sandbox: input.dangerously_disable_sandbox,
        return_code_interpretation: Some(String::from(interpretation)),
        structured_content: None,
        persisted_output_path: None,
        persisted_output_size: None,
        sandbox_status: Some(sandbox_status),
    }
}

fn sandbox_status_for_input(input: &BashCommandInput, cwd: &std::path::Path) -> SandboxStatus {
    let config = ConfigLoader::default_for(cwd).load().map_or_else(
        |_| SandboxConfig::default(),
        |runtime_config| runtime_config.sandbox().clone(),
    );
    let request = config.resolve_request(
        input.dangerously_disable_sandbox.map(|disabled| !disabled),
        input.namespace_restrictions,
        input.isolate_network,
        input.filesystem_mode,
        input.allowed_mounts.clone(),
    );
    resolve_sandbox_status_for_request(&request, cwd)
}

fn prepare_command(
    command: &str,
    cwd: &std::path::Path,
    sandbox_status: &SandboxStatus,
    create_dirs: bool,
) -> Command {
    if create_dirs {
        prepare_sandbox_dirs(cwd);
    }

    if let Some(launcher) = build_linux_sandbox_command(command, cwd, sandbox_status) {
        let mut prepared = Command::new(launcher.program);
        prepared.args(launcher.args);
        prepared.current_dir(cwd);
        if let Some(vars) = passthrough_env() {
            prepared.env_clear().envs(vars);
        }
        prepared.envs(launcher.env);
        prepared.envs(sandbox_toolchain_env());
        return prepared;
    }

    let mut prepared = Command::new("sh");
    prepared.arg("-lc").arg(command).current_dir(cwd);
    if let Some(vars) = passthrough_env() {
        prepared.env_clear().envs(vars);
    }
    if sandbox_status.filesystem_active {
        prepared.env("HOME", cwd.join(".sandbox-home"));
        prepared.env("TMPDIR", cwd.join(".sandbox-tmp"));
        prepared.envs(sandbox_toolchain_env());
    }
    prepared
}

fn prepare_tokio_command(
    command: &str,
    cwd: &std::path::Path,
    sandbox_status: &SandboxStatus,
    create_dirs: bool,
) -> TokioCommand {
    if create_dirs {
        prepare_sandbox_dirs(cwd);
    }

    let mut prepared =
        if let Some(launcher) = build_linux_sandbox_command(command, cwd, sandbox_status) {
            let mut cmd = TokioCommand::new(launcher.program);
            cmd.args(launcher.args);
            if let Some(vars) = passthrough_env() {
                cmd.env_clear().envs(vars);
            }
            cmd.envs(launcher.env);
            cmd.envs(sandbox_toolchain_env());
            cmd
        } else {
            let mut cmd = TokioCommand::new("sh");
            cmd.arg("-lc").arg(command);
            if let Some(vars) = passthrough_env() {
                cmd.env_clear().envs(vars);
            }
            if sandbox_status.filesystem_active {
                cmd.env("HOME", cwd.join(".sandbox-home"));
                cmd.env("TMPDIR", cwd.join(".sandbox-tmp"));
                cmd.envs(sandbox_toolchain_env());
            }
            cmd
        };

    prepared.current_dir(cwd);
    prepared.stdin(Stdio::null());
    prepared
}

/// Toolchain locators whose default is a directory under `HOME`, and that
/// directory's name.
///
/// Why: the sandbox's `HOME` remap moves these defaults into
/// `.sandbox-home`, where there is no toolchain. `rustup` then fails with
/// "could not choose a version of cargo to run", and the model's answer
/// was to rerun every bash call with `dangerouslyDisableSandbox` (F42-155,
/// 2026-12-02). Pinning them to the real home puts no new path in reach:
/// the remap is an env change, not a filesystem restriction, so an
/// absolute `~/.cargo` path was already readable and writable. Only
/// locators the tool reads on every run belong here; credentials and
/// config dirs (`~/.ssh`, `~/.config`, `~/.gitconfig`) never do. Tested by
/// `tests::sandboxed_bash_finds_the_real_toolchain_homes`.
const TOOLCHAIN_HOMES: &[(&str, &str)] = &[
    ("RUSTUP_HOME", ".rustup"),
    ("CARGO_HOME", ".cargo"),
    ("GOPATH", "go"),
    ("PYENV_ROOT", ".pyenv"),
];

/// The locators to set for a command whose `HOME` is remapped: each one the
/// host did not set itself, whose default directory exists under
/// `real_home`.
fn toolchain_homes(
    real_home: Option<&std::path::Path>,
    host_has: impl Fn(&str) -> bool,
) -> Vec<(&'static str, std::path::PathBuf)> {
    let Some(home) = real_home else {
        return Vec::new();
    };
    TOOLCHAIN_HOMES
        .iter()
        .filter(|(var, _)| !host_has(var))
        .map(|(var, dir)| (*var, home.join(dir)))
        .filter(|(_, path)| path.is_dir())
        .collect()
}

fn sandbox_toolchain_env() -> Vec<(&'static str, std::path::PathBuf)> {
    let real_home = env::var_os("HOME").map(std::path::PathBuf::from);
    toolchain_homes(real_home.as_deref(), |var| env::var_os(var).is_some())
}

fn prepare_sandbox_dirs(cwd: &std::path::Path) {
    let _ = std::fs::create_dir_all(cwd.join(".sandbox-home"));
    let _ = std::fs::create_dir_all(cwd.join(".sandbox-tmp"));
}

#[cfg(test)]
mod tests {
    use super::{execute_bash, BashCommandInput, BashCommandOutput};
    use crate::sandbox::FilesystemIsolationMode;
    use crate::sandbox::SandboxStatus;

    #[test]
    fn executes_simple_command() {
        let output = execute_bash(BashCommandInput {
            command: String::from("printf 'hello'"),
            timeout: Some(1_000),
            description: None,
            run_in_background: Some(false),
            dangerously_disable_sandbox: Some(false),
            namespace_restrictions: Some(false),
            isolate_network: Some(false),
            filesystem_mode: Some(FilesystemIsolationMode::WorkspaceOnly),
            allowed_mounts: None,
        })
        .expect("bash command should execute");

        assert_eq!(output.stdout, "hello");
        assert!(!output.interrupted);
        assert!(output.sandbox_status.is_some());
    }

    fn env_of(dangerously_disable_sandbox: bool, background_file: Option<&str>) -> String {
        let command = match background_file {
            Some(path) => format!("env > '{path}'"),
            None => String::from("env"),
        };
        let output = execute_bash(BashCommandInput {
            command,
            timeout: Some(5_000),
            description: None,
            run_in_background: Some(background_file.is_some()),
            dangerously_disable_sandbox: Some(dangerously_disable_sandbox),
            namespace_restrictions: Some(false),
            isolate_network: Some(false),
            filesystem_mode: Some(FilesystemIsolationMode::WorkspaceOnly),
            allowed_mounts: None,
        })
        .expect("bash command should execute");
        match background_file {
            None => output.stdout,
            Some(path) => {
                for _ in 0..100 {
                    if let Ok(text) = std::fs::read_to_string(path) {
                        if text.contains("PATH=") {
                            return text;
                        }
                    }
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                panic!("background env never wrote {path}");
            }
        }
    }

    /// Attack shape: a credential sitting in the daemon's environment
    /// (an `EnvironmentFile`, a launchd plist, a parent shell) must not
    /// reach a command the model runs, sandboxed or not, foreground or
    /// background. What a shell needs to work still arrives.
    #[test]
    fn ambient_env_is_not_passed_to_bash() {
        let _guard = crate::test_env_lock();
        std::env::remove_var(super::ENV_ALLOW_VAR);
        std::env::set_var("CLAW_TEST_AMBIENT_SECRET", "hunter2-ambient");
        std::env::set_var("HF_TOKEN", "hunter2-hf");
        std::env::set_var("LC_CLAWTEST", "kept-locale");
        let dir = std::env::temp_dir().join(format!("claw-bash-env-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bg = dir.join("bg.txt");
        let outputs = [
            env_of(false, None),
            env_of(true, None),
            env_of(true, Some(bg.to_str().unwrap())),
        ];
        std::env::remove_var("CLAW_TEST_AMBIENT_SECRET");
        std::env::remove_var("HF_TOKEN");
        std::env::remove_var("LC_CLAWTEST");
        let _ = std::fs::remove_dir_all(&dir);
        for env in &outputs {
            assert!(!env.contains("hunter2"), "ambient secret leaked:\n{env}");
            assert!(env.contains("PATH="), "PATH missing:\n{env}");
            assert!(env.contains("HOME="), "HOME missing:\n{env}");
            assert!(
                env.contains("LC_CLAWTEST=kept-locale"),
                "LC_* dropped:\n{env}"
            );
        }
        // The sandbox's HOME remap still wins over the passed-through HOME.
        assert!(outputs[0].contains(".sandbox-home"), "{}", outputs[0]);
    }

    /// A sandboxed command still finds a toolchain installed under the real
    /// home (F42-155: `cargo` failed because `RUSTUP_HOME` defaulted into
    /// `.sandbox-home`). A fake home stands in for `~/.rustup`.
    #[test]
    fn sandboxed_bash_finds_the_real_toolchain_homes() {
        let _guard = crate::test_env_lock();
        let home = std::env::temp_dir().join(format!("claw-bash-home-{}", std::process::id()));
        std::fs::create_dir_all(home.join(".rustup")).unwrap();
        std::fs::write(home.join(".rustup/marker"), "real-rustup").unwrap();
        let saved_home = std::env::var_os("HOME");
        let saved_rustup = std::env::var_os("RUSTUP_HOME");
        std::env::set_var("HOME", &home);
        std::env::remove_var("RUSTUP_HOME");
        std::env::remove_var(super::ENV_ALLOW_VAR);
        let output = execute_bash(BashCommandInput {
            command: String::from(r#"printf '%s|%s' "$HOME" "$(cat "$RUSTUP_HOME/marker")""#),
            timeout: Some(5_000),
            description: None,
            run_in_background: Some(false),
            dangerously_disable_sandbox: Some(false),
            namespace_restrictions: Some(false),
            isolate_network: Some(false),
            filesystem_mode: Some(FilesystemIsolationMode::WorkspaceOnly),
            allowed_mounts: None,
        });
        match saved_home {
            Some(v) => std::env::set_var("HOME", v),
            None => std::env::remove_var("HOME"),
        }
        if let Some(v) = saved_rustup {
            std::env::set_var("RUSTUP_HOME", v);
        }
        let _ = std::fs::remove_dir_all(&home);
        let output = output.expect("bash command should execute");
        let (seen_home, marker) = output.stdout.split_once('|').expect("two fields");
        assert!(
            seen_home.ends_with(".sandbox-home"),
            "HOME not remapped: {seen_home}"
        );
        assert_eq!(marker, "real-rustup", "stderr: {}", output.stderr);
    }

    /// `timeout: 900` meant 15 minutes, not 900 ms (F42-157). A real
    /// millisecond value passes through unchanged.
    #[test]
    fn small_timeouts_are_read_as_seconds() {
        assert_eq!(super::timeout_ms(900), 900_000);
        assert_eq!(super::timeout_ms(1), 1_000);
        assert_eq!(super::timeout_ms(999), 999_000);
        assert_eq!(super::timeout_ms(1_000), 1_000);
        assert_eq!(super::timeout_ms(600_000), 600_000);
        // End to end: a 1-second sleep under `timeout: 2` completes, where
        // 2 ms would have killed it.
        let output = execute_bash(BashCommandInput {
            command: String::from("sleep 1; printf done"),
            timeout: Some(2),
            description: None,
            run_in_background: Some(false),
            dangerously_disable_sandbox: Some(false),
            namespace_restrictions: Some(false),
            isolate_network: Some(false),
            filesystem_mode: Some(FilesystemIsolationMode::WorkspaceOnly),
            allowed_mounts: None,
        })
        .expect("bash command should execute");
        assert_eq!(output.stdout, "done", "stderr: {}", output.stderr);
        assert!(!output.interrupted);
    }

    /// A locator the host set itself is left alone, and one whose default
    /// directory doesn't exist is not invented.
    #[test]
    fn toolchain_homes_keeps_host_values_and_skips_missing_dirs() {
        let home = std::env::temp_dir().join(format!("claw-tc-homes-{}", std::process::id()));
        std::fs::create_dir_all(home.join(".rustup")).unwrap();
        std::fs::create_dir_all(home.join(".cargo")).unwrap();
        let set = super::toolchain_homes(Some(&home), |var| var == "CARGO_HOME");
        let _ = std::fs::remove_dir_all(&home);
        assert_eq!(set, vec![("RUSTUP_HOME", home.join(".rustup"))]);
        assert!(super::toolchain_homes(None, |_| false).is_empty());
    }

    /// `CLAW_BASH_ENV_ALLOW` adds names and `PREFIX*` patterns per host;
    /// `*` alone restores full inheritance.
    #[test]
    fn env_allowlist_is_extendable_per_host() {
        let _guard = crate::test_env_lock();
        std::env::set_var("CLAW_TEST_EXTRA", "extra-ok");
        std::env::set_var("CLAWPFX_ONE", "pfx-ok");
        std::env::set_var("CLAW_TEST_OTHER", "other-dropped");
        std::env::set_var(super::ENV_ALLOW_VAR, " CLAW_TEST_EXTRA , CLAWPFX_* ");
        let extended = env_of(true, None);
        std::env::set_var(super::ENV_ALLOW_VAR, "*");
        let inherit = env_of(true, None);
        std::env::remove_var(super::ENV_ALLOW_VAR);
        std::env::remove_var("CLAW_TEST_EXTRA");
        std::env::remove_var("CLAWPFX_ONE");
        std::env::remove_var("CLAW_TEST_OTHER");
        assert!(extended.contains("CLAW_TEST_EXTRA=extra-ok"), "{extended}");
        assert!(extended.contains("CLAWPFX_ONE=pfx-ok"), "{extended}");
        assert!(!extended.contains("other-dropped"), "{extended}");
        assert!(inherit.contains("other-dropped"), "{inherit}");
    }

    #[test]
    fn disables_sandbox_when_requested() {
        let output = execute_bash(BashCommandInput {
            command: String::from("printf 'hello'"),
            timeout: Some(1_000),
            description: None,
            run_in_background: Some(false),
            dangerously_disable_sandbox: Some(true),
            namespace_restrictions: None,
            isolate_network: None,
            filesystem_mode: None,
            allowed_mounts: None,
        })
        .expect("bash command should execute");

        assert!(!output.sandbox_status.expect("sandbox status").enabled);
    }

    fn trivial_output(stdout: &str, sandbox: Option<SandboxStatus>) -> BashCommandOutput {
        BashCommandOutput {
            stdout: stdout.into(),
            stderr: String::new(),
            raw_output_path: None,
            interrupted: false,
            is_image: None,
            background_task_id: None,
            backgrounded_by_user: None,
            assistant_auto_backgrounded: None,
            dangerously_disable_sandbox: None,
            return_code_interpretation: None,
            no_output_expected: Some(stdout.is_empty()),
            structured_content: None,
            persisted_output_path: None,
            persisted_output_size: None,
            sandbox_status: sandbox,
        }
    }

    /// Backs the size rule on `BashCommandOutput`: no `null`s, the sandbox
    /// as one string, and a trivial result well under 250 bytes.
    #[test]
    fn bash_output_json_is_compact() {
        let remapped = SandboxStatus {
            enabled: true,
            filesystem_active: true,
            fallback_reason: Some("namespace isolation unavailable".into()),
            ..SandboxStatus::default()
        };
        let json = serde_json::to_string(&trivial_output("", Some(remapped))).unwrap();
        assert_eq!(
            json,
            r#"{"stdout":"","stderr":"","interrupted":false,"noOutputExpected":true,"sandbox":"HOME=./.sandbox-home TMPDIR=./.sandbox-tmp"}"#
        );
        assert!(json.len() < 250, "{} bytes: {json}", json.len());
        assert!(!json.contains("null"));

        // A sandbox that changed nothing leaves no key at all.
        let inert =
            serde_json::to_string(&trivial_output("hi\n", Some(SandboxStatus::default()))).unwrap();
        assert_eq!(
            inert,
            r#"{"stdout":"hi\n","stderr":"","interrupted":false,"noOutputExpected":false}"#
        );
    }

    #[test]
    fn bash_output_round_trips_without_sandbox_status() {
        let out = trivial_output(
            "x",
            Some(SandboxStatus {
                enabled: true,
                filesystem_active: true,
                ..SandboxStatus::default()
            }),
        );
        let json = serde_json::to_string(&out).unwrap();
        let back: BashCommandOutput = serde_json::from_str(&json).unwrap();
        assert_eq!(back.stdout, "x");
        assert_eq!(back.sandbox_status, None);
    }
}

/// A timed-out, cancelled or backgrounded command must leave nothing
/// behind: no live descendant and no zombie. Each test starts `sleep 300`
/// under a shell that records its own pid and the sleep's, then checks
/// those pids (never a `pgrep -f` pattern, which can match the test
/// runner's own command line).
#[cfg(all(test, unix))]
mod kill_tests {
    use super::{execute_bash, with_bash_cancel, BashCommandInput};
    use rustix::process::{kill_process, test_kill_process, test_kill_process_group, Pid, Signal};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    fn input(command: String, timeout: Option<u64>, background: bool) -> BashCommandInput {
        BashCommandInput {
            command,
            timeout,
            description: None,
            run_in_background: Some(background),
            dangerously_disable_sandbox: Some(true),
            namespace_restrictions: None,
            isolate_network: None,
            filesystem_mode: None,
            allowed_mounts: None,
        }
    }

    /// A scratch dir whose pid file lists every process the test started;
    /// dropping it SIGKILLs any of them still alive, so a failing run
    /// (the old code) does not leave a `sleep 300` behind.
    struct Pids {
        dir: PathBuf,
    }

    impl Pids {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "claw-bash-kill-{tag}-{}-{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self { dir }
        }
        fn file(&self) -> PathBuf {
            self.dir.join("pids")
        }
        /// Shell pid first (its own process group leader), then the sleep.
        fn script(&self) -> String {
            let f = self.file();
            let f = f.display();
            format!("echo $$ > '{f}'; sleep 300 & echo $! >> '{f}'; wait")
        }
        fn read(&self) -> Vec<i32> {
            for _ in 0..100 {
                let text = std::fs::read_to_string(self.file()).unwrap_or_default();
                let pids: Vec<i32> = text.lines().filter_map(|l| l.trim().parse().ok()).collect();
                if pids.len() >= 2 {
                    return pids;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            panic!(
                "command never recorded its pids in {}",
                self.file().display()
            );
        }
    }

    impl Drop for Pids {
        fn drop(&mut self) {
            let text = std::fs::read_to_string(self.file()).unwrap_or_default();
            for pid in text.lines().filter_map(|l| l.trim().parse::<i32>().ok()) {
                if let Some(pid) = Pid::from_raw(pid).filter(|_| pid > 1) {
                    let _ = kill_process(pid, Signal::KILL);
                }
            }
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// `kill(pid, 0)`: true while the pid exists, zombie included.
    fn exists(pid: i32) -> bool {
        Pid::from_raw(pid).is_some_and(|pid| test_kill_process(pid).is_ok())
    }

    fn gone_within(pid: i32, limit: Duration) -> bool {
        let start = Instant::now();
        while start.elapsed() < limit {
            if !exists(pid) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        !exists(pid)
    }

    fn assert_all_gone(pids: &[i32], dir: &Path) {
        for &pid in pids {
            assert!(
                gone_within(pid, Duration::from_secs(3)),
                "pid {pid} (from {}) is still alive or an unreaped zombie",
                dir.display()
            );
        }
        // The shell was its own group leader, so nothing in its group is left.
        let group_left =
            Pid::from_raw(pids[0]).is_some_and(|pgid| test_kill_process_group(pgid).is_ok());
        assert!(!group_left, "process group {} still has members", pids[0]);
    }

    #[test]
    fn timed_out_command_leaves_no_live_descendant() {
        let pids = Pids::new("timeout");
        let start = Instant::now();
        let output = execute_bash(input(pids.script(), Some(1_000), false)).unwrap();
        assert!(output.interrupted);
        assert_eq!(
            output.return_code_interpretation.as_deref(),
            Some("timeout")
        );
        assert!(start.elapsed() < Duration::from_secs(10));
        assert_all_gone(&pids.read(), &pids.dir);
    }

    #[test]
    fn cancelled_command_leaves_no_live_descendant() {
        let pids = Pids::new("cancel");
        let flag = Arc::new(AtomicBool::new(false));
        let setter = {
            let flag = flag.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(400));
                flag.store(true, Ordering::Relaxed);
            })
        };
        let start = Instant::now();
        // No timeout: only the cancel flag can end it.
        let output = with_bash_cancel(flag.clone(), || {
            execute_bash(input(pids.script(), None, false))
        })
        .unwrap();
        setter.join().unwrap();
        assert!(output.interrupted);
        assert_eq!(
            output.return_code_interpretation.as_deref(),
            Some("cancelled")
        );
        assert!(start.elapsed() < Duration::from_secs(10));
        assert_all_gone(&pids.read(), &pids.dir);

        // A flag already set means the next command never starts.
        let marker = pids.dir.join("ran");
        let output = with_bash_cancel(flag, || {
            execute_bash(input(format!("touch '{}'", marker.display()), None, false))
        })
        .unwrap();
        assert_eq!(
            output.return_code_interpretation.as_deref(),
            Some("cancelled")
        );
        assert!(!marker.exists());
        // Outside the scope, the thread has no cancel flag again.
        assert!(super::current_cancel().is_none());
    }

    #[test]
    fn background_command_is_reaped_when_it_exits() {
        let output = execute_bash(input("exit 0".into(), None, true)).unwrap();
        let pid: i32 = output.background_task_id.unwrap().parse().unwrap();
        assert!(
            gone_within(pid, Duration::from_secs(5)),
            "background shell {pid} exited but was never reaped (zombie)"
        );
    }
}

/// Maximum output bytes before truncation (16 KiB, matching upstream).
const MAX_OUTPUT_BYTES: usize = 16_384;

/// Truncate output to `MAX_OUTPUT_BYTES`, appending a marker when trimmed.
fn truncate_output(s: &str) -> String {
    if s.len() <= MAX_OUTPUT_BYTES {
        return s.to_string();
    }
    // Find the last valid UTF-8 boundary at or before MAX_OUTPUT_BYTES
    let mut end = MAX_OUTPUT_BYTES;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    let mut truncated = s[..end].to_string();
    truncated.push_str("\n\n[output truncated — exceeded 16384 bytes]");
    truncated
}

#[cfg(test)]
mod truncation_tests {
    use super::*;

    #[test]
    fn short_output_unchanged() {
        let s = "hello world";
        assert_eq!(truncate_output(s), s);
    }

    #[test]
    fn long_output_truncated() {
        let s = "x".repeat(20_000);
        let result = truncate_output(&s);
        assert!(result.len() < 20_000);
        assert!(result.ends_with("[output truncated — exceeded 16384 bytes]"));
    }

    #[test]
    fn exact_boundary_unchanged() {
        let s = "a".repeat(MAX_OUTPUT_BYTES);
        assert_eq!(truncate_output(&s), s);
    }

    #[test]
    fn one_over_boundary_truncated() {
        let s = "a".repeat(MAX_OUTPUT_BYTES + 1);
        let result = truncate_output(&s);
        assert!(result.contains("[output truncated"));
    }
}
