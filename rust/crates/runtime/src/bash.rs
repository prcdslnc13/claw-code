use std::env;
use std::io;
use std::process::{Command, Stdio};
use std::time::Duration;

use serde::{Deserialize, Serialize};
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

/// Executes a shell command with the requested sandbox settings.
pub fn execute_bash(input: BashCommandInput) -> io::Result<BashCommandOutput> {
    let cwd = env::current_dir()?;
    let sandbox_status = sandbox_status_for_input(&input, &cwd);

    if input.run_in_background.unwrap_or(false) {
        let mut child = prepare_command(&input.command, &cwd, &sandbox_status, false);
        let child = child
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;

        return Ok(BashCommandOutput {
            stdout: String::new(),
            stderr: String::new(),
            raw_output_path: None,
            interrupted: false,
            is_image: None,
            background_task_id: Some(child.id().to_string()),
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
    runtime.block_on(execute_bash_async(input, sandbox_status, cwd))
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

async fn execute_bash_async(
    input: BashCommandInput,
    sandbox_status: SandboxStatus,
    cwd: std::path::PathBuf,
) -> io::Result<BashCommandOutput> {
    // Detect and emit ship provenance for git push operations
    detect_and_emit_ship_prepared(&input.command);

    let mut command = prepare_tokio_command(&input.command, &cwd, &sandbox_status, true);

    let output_result = if let Some(timeout_ms) = input.timeout {
        match timeout(Duration::from_millis(timeout_ms), command.output()).await {
            Ok(result) => (result?, false),
            Err(_) => {
                return Ok(BashCommandOutput {
                    stdout: String::new(),
                    stderr: format!("Command exceeded timeout of {timeout_ms} ms"),
                    raw_output_path: None,
                    interrupted: true,
                    is_image: None,
                    background_task_id: None,
                    backgrounded_by_user: None,
                    assistant_auto_backgrounded: None,
                    dangerously_disable_sandbox: input.dangerously_disable_sandbox,
                    return_code_interpretation: Some(String::from("timeout")),
                    no_output_expected: Some(true),
                    structured_content: None,
                    persisted_output_path: None,
                    persisted_output_size: None,
                    sandbox_status: Some(sandbox_status),
                });
            }
        }
    } else {
        (command.output().await?, false)
    };

    let (output, interrupted) = output_result;
    let stdout = truncate_output(&String::from_utf8_lossy(&output.stdout));
    let stderr = truncate_output(&String::from_utf8_lossy(&output.stderr));
    let no_output_expected = Some(stdout.trim().is_empty() && stderr.trim().is_empty());
    let return_code_interpretation = output.status.code().and_then(|code| {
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
        interrupted,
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
            }
            cmd
        };

    prepared.current_dir(cwd);
    prepared.stdin(Stdio::null());
    prepared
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
