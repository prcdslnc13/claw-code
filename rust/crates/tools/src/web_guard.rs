//! WebFetch's guard against server-side request forgery and oversized bodies.
//!
//! The model chooses WebFetch's URL, and any page it fetches can redirect,
//! so without this guard one approved fetch reaches whatever the host can:
//! the model servers and the harness itself on loopback, LAN and mesh
//! services (RFC 1918, the CGNAT range 100.64.0.0/10 that overlay networks
//! use), and cloud metadata at 169.254.169.254.
//!
//! How the guard works:
//! - Every hostname goes through [`GuardedResolver`], which resolves it,
//!   checks *every* A/AAAA answer, and hands the connector only those
//!   vetted addresses. The address that was checked is the address that
//!   is connected to, so a DNS answer that changes between check and
//!   connect (rebinding) cannot slip through.
//! - IP-literal hosts never reach a resolver (hyper connects to them
//!   directly), so [`FetchGuard::check_url`] checks them on the first URL
//!   and, through [`redirect_policy`], on every redirect hop. The `url`
//!   crate has already turned `2130706433`, `0x7f.1` and `0177.0.0.1`
//!   into `127.0.0.1` by then.
//! - The client ignores proxy settings: through a proxy, the resolver
//!   would vet the proxy's address instead of the destination's.
//! - The body is read through [`read_capped`], never `Response::text()`.

use std::error::Error as StdError;
use std::fmt;
use std::io::Read;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use reqwest::blocking::{Client, Response};
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use reqwest::redirect::Policy;
use reqwest::Url;

/// Most bytes of a response body WebFetch reads. The tool result is a
/// preview of under a thousand characters, so the cap exists only to keep
/// a hostile or huge response from exhausting the harness's memory; it is
/// generous so long documentation pages still parse whole.
/// Test: `body_cap_default_is_between_two_and_four_mib`.
pub(crate) const MAX_FETCH_BODY_BYTES: usize = 4 * 1024 * 1024;

/// Opt-in that lets WebFetch reach loopback (`localhost`, `127.0.0.0/8`,
/// `::1`). Off by default.
///
/// Why: loopback is where the most sensitive services on a workstation
/// listen (model servers, the harness's own sockets and web UI), and a
/// redirect from any approved public page can point there. Users who
/// fetch local docs can turn it on; even then loopback is reachable only
/// through a host spelled as loopback (`localhost`, `127.x`, `[::1]`) and
/// only while the redirect chain has never left loopback, so a public page
/// still cannot redirect into it. Tests: `loopback_opt_in_*`.
pub(crate) const ALLOW_LOOPBACK_ENV: &str = "CLAWD_WEB_FETCH_ALLOW_LOOPBACK";

const MAX_REDIRECTS: usize = 10;

/// What WebFetch may reach. Built from the environment in production;
/// tests build it directly.
#[derive(Debug, Clone)]
pub(crate) struct FetchPolicy {
    pub(crate) allow_loopback: bool,
    pub(crate) max_body_bytes: usize,
    /// IP-literal socket addresses treated as an ordinary public server.
    /// Only tests set it: their "public" server has to listen on loopback,
    /// and this lets them exercise the redirect checks from it.
    pub(crate) exempt: Vec<SocketAddr>,
}

impl FetchPolicy {
    pub(crate) fn from_env() -> Self {
        let allow_loopback = std::env::var(ALLOW_LOOPBACK_ENV).is_ok_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        });
        Self {
            allow_loopback,
            max_body_bytes: MAX_FETCH_BODY_BYTES,
            exempt: Vec::new(),
        }
    }
}

/// Address ranges WebFetch refuses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BlockedRange {
    Loopback,
    Unspecified,
    LinkLocal,
    Private,
    SharedCgnat,
    UniqueLocal,
    SiteLocal,
    Multicast,
    Reserved,
}

impl BlockedRange {
    fn describe(self) -> &'static str {
        match self {
            Self::Loopback => "a loopback address",
            Self::Unspecified => "an unspecified (this-host) address",
            Self::LinkLocal => "a link-local address (includes cloud metadata 169.254.169.254)",
            Self::Private => "a private RFC 1918 address",
            Self::SharedCgnat => "a CGNAT/overlay-network address (100.64.0.0/10)",
            Self::UniqueLocal => "an IPv6 unique-local address (fc00::/7)",
            Self::SiteLocal => "an IPv6 site-local address (fec0::/10)",
            Self::Multicast => "a multicast address",
            Self::Reserved => "a reserved or broadcast address",
        }
    }
}

/// The blocked range `ip` falls in, or `None` for a public address.
pub(crate) fn classify_ip(ip: IpAddr) -> Option<BlockedRange> {
    match ip {
        IpAddr::V4(v4) => classify_v4(v4),
        IpAddr::V6(v6) => classify_v6(v6),
    }
}

fn classify_v4(ip: Ipv4Addr) -> Option<BlockedRange> {
    let [a, b, _, _] = ip.octets();
    if a == 0 {
        // 0.0.0.0/8: connecting to 0.0.0.0 reaches this host's listeners.
        return Some(BlockedRange::Unspecified);
    }
    if a == 127 {
        return Some(BlockedRange::Loopback);
    }
    if a == 10 || (a == 172 && (16..=31).contains(&b)) || (a == 192 && b == 168) {
        return Some(BlockedRange::Private);
    }
    if a == 100 && (64..=127).contains(&b) {
        return Some(BlockedRange::SharedCgnat);
    }
    if a == 169 && b == 254 {
        return Some(BlockedRange::LinkLocal);
    }
    if (224..=239).contains(&a) {
        return Some(BlockedRange::Multicast);
    }
    if a >= 240 {
        // 240.0.0.0/4, including the 255.255.255.255 broadcast address.
        return Some(BlockedRange::Reserved);
    }
    None
}

fn classify_v6(ip: Ipv6Addr) -> Option<BlockedRange> {
    if ip.is_unspecified() {
        return Some(BlockedRange::Unspecified);
    }
    if ip.is_loopback() {
        return Some(BlockedRange::Loopback);
    }
    if let Some(v4) = embedded_v4(ip) {
        return classify_v4(v4);
    }
    let first = ip.segments()[0];
    if first & 0xfe00 == 0xfc00 {
        return Some(BlockedRange::UniqueLocal);
    }
    if first & 0xffc0 == 0xfe80 {
        return Some(BlockedRange::LinkLocal);
    }
    if first & 0xffc0 == 0xfec0 {
        return Some(BlockedRange::SiteLocal);
    }
    if first & 0xff00 == 0xff00 {
        return Some(BlockedRange::Multicast);
    }
    None
}

/// The IPv4 address carried inside an IPv6 one that a stack or gateway
/// would deliver to IPv4: IPv4-mapped (`::ffff:a.b.c.d`), IPv4-compatible
/// (`::a.b.c.d`) and NAT64 (`64:ff9b::a.b.c.d`).
fn embedded_v4(ip: Ipv6Addr) -> Option<Ipv4Addr> {
    let s = ip.segments();
    let tail = Ipv4Addr::new(
        (s[6] >> 8) as u8,
        (s[6] & 0xff) as u8,
        (s[7] >> 8) as u8,
        (s[7] & 0xff) as u8,
    );
    let mapped = s[..5] == [0; 5] && s[5] == 0xffff;
    let compatible = s[..6] == [0; 6];
    let nat64 = s[0] == 0x64 && s[1] == 0xff9b && s[2..6] == [0; 4];
    (mapped || compatible || nat64).then_some(tail)
}

/// Why a destination was refused. Travels inside reqwest's error chain
/// from the resolver and the redirect policy; [`describe_send_error`]
/// digs it back out so the user sees this text, not "error sending
/// request".
#[derive(Debug)]
pub(crate) struct BlockedDestination(String);

impl fmt::Display for BlockedDestination {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl StdError for BlockedDestination {}

fn blocked(target: &str, ip: IpAddr, range: BlockedRange) -> BlockedDestination {
    let hint = if range == BlockedRange::Loopback {
        format!(
            " Loopback is off unless {ALLOW_LOOPBACK_ENV}=1 is set for the harness, and even then \
             only for hosts spelled localhost, 127.x or [::1] that no redirect led to."
        )
    } else {
        String::new()
    };
    BlockedDestination(format!(
        "WebFetch refused {target}: {ip} is {}. WebFetch only reaches public internet addresses.{hint}",
        range.describe()
    ))
}

/// One fetch's guard: the policy plus whether loopback is still allowed
/// on this redirect chain.
#[derive(Debug)]
pub(crate) struct FetchGuard {
    policy: FetchPolicy,
    loopback_ok: AtomicBool,
}

impl FetchGuard {
    pub(crate) fn new(policy: FetchPolicy) -> Arc<Self> {
        let loopback_ok = AtomicBool::new(policy.allow_loopback);
        Arc::new(Self {
            policy,
            loopback_ok,
        })
    }

    fn loopback_ok(&self) -> bool {
        self.loopback_ok.load(Ordering::SeqCst)
    }

    fn is_exempt(&self, url: &Url, ip: IpAddr) -> bool {
        url.port_or_known_default()
            .is_some_and(|port| self.policy.exempt.contains(&SocketAddr::new(ip, port)))
    }

    /// True when `url`'s host is spelled as loopback: a `localhost` name
    /// or a loopback IP literal.
    fn spelled_as_loopback(&self, url: &Url) -> bool {
        match url.host() {
            Some(url::Host::Domain(domain)) => is_localhost_name(domain),
            Some(url::Host::Ipv4(v4)) => {
                let ip = IpAddr::V4(v4);
                classify_ip(ip) == Some(BlockedRange::Loopback) && !self.is_exempt(url, ip)
            }
            Some(url::Host::Ipv6(v6)) => {
                let ip = IpAddr::V6(v6);
                classify_ip(ip) == Some(BlockedRange::Loopback) && !self.is_exempt(url, ip)
            }
            None => false,
        }
    }

    /// Record a URL this chain has requested. Once the chain touches a
    /// host not spelled as loopback, loopback stays off for the rest of
    /// it, opt-in or not.
    fn note_requested(&self, url: &Url) {
        if !self.spelled_as_loopback(url) {
            self.loopback_ok.store(false, Ordering::SeqCst);
        }
    }

    /// Check a URL before requesting it: the first URL and every redirect
    /// target. Hostnames pass here and are vetted by [`GuardedResolver`]
    /// when connected to, except `localhost` names when loopback is off
    /// (a pooled connection could otherwise skip the resolver).
    pub(crate) fn check_url(&self, url: &Url) -> Result<(), BlockedDestination> {
        if !matches!(url.scheme(), "http" | "https") {
            return Err(BlockedDestination(format!(
                "WebFetch refused {url}: only http and https URLs are allowed."
            )));
        }
        let ip = match url.host() {
            Some(url::Host::Ipv4(v4)) => IpAddr::V4(v4),
            Some(url::Host::Ipv6(v6)) => IpAddr::V6(v6),
            Some(url::Host::Domain(domain)) => {
                if is_localhost_name(domain) && !self.loopback_ok() {
                    return Err(blocked(
                        url.as_str(),
                        IpAddr::V4(Ipv4Addr::LOCALHOST),
                        BlockedRange::Loopback,
                    ));
                }
                return Ok(());
            }
            None => {
                return Err(BlockedDestination(format!(
                    "WebFetch refused {url}: the URL has no host."
                )))
            }
        };
        if self.is_exempt(url, ip) {
            return Ok(());
        }
        match classify_ip(ip) {
            None => Ok(()),
            Some(BlockedRange::Loopback) if self.loopback_ok() => Ok(()),
            Some(range) => Err(blocked(url.as_str(), ip, range)),
        }
    }

    /// Check every address `host` resolved to. One blocked answer refuses
    /// the host: picking the public answers would let a name that also
    /// points inside the network through on a later connection attempt.
    pub(crate) fn check_resolved(
        &self,
        host: &str,
        addrs: &[SocketAddr],
    ) -> Result<(), BlockedDestination> {
        let loopback_ok = self.loopback_ok() && is_localhost_name(host);
        for addr in addrs {
            let ip = addr.ip();
            match classify_ip(ip) {
                None => {}
                Some(BlockedRange::Loopback) if loopback_ok => {}
                Some(range) => return Err(blocked(host, ip, range)),
            }
        }
        Ok(())
    }
}

fn is_localhost_name(host: &str) -> bool {
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    host == "localhost" || host.ends_with(".localhost")
}

/// Resolver that vets every answer before the connector sees it.
struct GuardedResolver(Arc<FetchGuard>);

impl Resolve for GuardedResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let guard = Arc::clone(&self.0);
        let host = name.as_str().to_string();
        Box::pin(async move {
            let addrs: Vec<SocketAddr> =
                tokio::net::lookup_host((host.as_str(), 0)).await?.collect();
            guard.check_resolved(&host, &addrs)?;
            let addrs: Addrs = Box::new(addrs.into_iter());
            Ok(addrs)
        })
    }
}

/// Follow up to ten redirects, checking each target with the guard.
/// Redirects are the main way past a URL check: they are never upgraded
/// to https, and the model never sees the target before it is fetched.
fn redirect_policy(guard: Arc<FetchGuard>) -> Policy {
    Policy::custom(move |attempt| {
        if attempt.previous().len() > MAX_REDIRECTS {
            return attempt.error("too many redirects");
        }
        for url in attempt.previous() {
            guard.note_requested(url);
        }
        match guard.check_url(attempt.url()) {
            Ok(()) => attempt.follow(),
            Err(error) => attempt.error(error),
        }
    })
}

/// The HTTP client for one WebFetch call. Build a new one per call: the
/// guard carries per-chain state.
pub(crate) fn build_guarded_client(guard: &Arc<FetchGuard>) -> Result<Client, String> {
    Client::builder()
        .timeout(Duration::from_secs(20))
        .redirect(redirect_policy(Arc::clone(guard)))
        .dns_resolver(Arc::new(GuardedResolver(Arc::clone(guard))))
        .no_proxy()
        .user_agent("clawd-rust-tools/0.1")
        .build()
        .map_err(|error| error.to_string())
}

/// Text for a failed request: the guard's own reason when it caused the
/// failure, otherwise reqwest's message.
pub(crate) fn describe_send_error(error: &reqwest::Error) -> String {
    let mut source: Option<&(dyn StdError + 'static)> = Some(error);
    while let Some(current) = source {
        if let Some(blocked) = current.downcast_ref::<BlockedDestination>() {
            return blocked.to_string();
        }
        source = current.source();
    }
    error.to_string()
}

/// Read at most `cap` bytes of the body. Returns the bytes and whether
/// the body went on past the cap; the rest is never read.
pub(crate) fn read_capped(response: Response, cap: usize) -> Result<(Vec<u8>, bool), String> {
    let limit = u64::try_from(cap).unwrap_or(u64::MAX).saturating_add(1);
    let mut body = Vec::new();
    response
        .take(limit)
        .read_to_end(&mut body)
        .map_err(|error| error.to_string())?;
    let truncated = body.len() > cap;
    body.truncate(cap);
    Ok((body, truncated))
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::{IpAddr, SocketAddr, TcpListener};
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    use reqwest::Url;

    use super::{
        classify_ip, BlockedRange, FetchGuard, FetchPolicy, GuardedResolver, MAX_FETCH_BODY_BYTES,
    };
    use crate::{execute_web_fetch_with, normalize_fetch_url, WebFetchInput};

    type Handler = Arc<dyn Fn(&str) -> Vec<u8> + Send + Sync>;

    /// A one-response-per-connection HTTP server on 127.0.0.1. Ignores
    /// write errors: the client hangs up early when the body cap bites.
    fn spawn_server(handler: Handler) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind test server");
        let addr = listener.local_addr().expect("local addr");
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut buf = [0_u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let request = String::from_utf8_lossy(&buf[..n]).into_owned();
                let line = request.lines().next().unwrap_or_default().to_string();
                let _ = stream.write_all(&handler(&line));
                thread::sleep(Duration::from_millis(5));
            }
        });
        addr
    }

    fn ok_text(body: &str) -> Vec<u8> {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    }

    fn redirect_to(target: String) -> Handler {
        Arc::new(move |_| {
            format!(
                "HTTP/1.1 302 Found\r\nLocation: {target}\r\nContent-Length: 0\r\n\
                 Connection: close\r\n\r\n"
            )
            .into_bytes()
        })
    }

    fn secret_server() -> SocketAddr {
        spawn_server(Arc::new(|_| ok_text("INTERNAL-SECRET-4242")))
    }

    fn policy(allow_loopback: bool, exempt: Vec<SocketAddr>) -> FetchPolicy {
        FetchPolicy {
            allow_loopback,
            max_body_bytes: MAX_FETCH_BODY_BYTES,
            exempt,
        }
    }

    fn fetch(url: &str, policy: &FetchPolicy) -> Result<serde_json::Value, String> {
        let input = WebFetchInput {
            url: url.to_string(),
            prompt: "show the content".to_string(),
        };
        execute_web_fetch_with(&input, policy)
            .map(|output| serde_json::to_value(output).expect("serialize output"))
    }

    fn assert_refused(result: Result<serde_json::Value, String>, needle: &str) {
        match result {
            Ok(output) => panic!("fetch should be refused, got {output}"),
            Err(error) => {
                assert!(
                    error.contains("WebFetch refused"),
                    "unexpected error: {error}"
                );
                assert!(
                    error.contains(needle),
                    "error should mention {needle:?}: {error}"
                );
            }
        }
    }

    fn check(url: &str, guard: &FetchGuard) -> Result<(), String> {
        let url = Url::parse(url).expect("valid url");
        guard.check_url(&url).map_err(|e| e.to_string())
    }

    #[test]
    fn classify_blocks_every_internal_range() {
        let cases: &[(&str, BlockedRange)] = &[
            ("127.0.0.1", BlockedRange::Loopback),
            ("127.255.255.254", BlockedRange::Loopback),
            ("0.0.0.0", BlockedRange::Unspecified),
            ("0.1.2.3", BlockedRange::Unspecified),
            ("10.0.0.1", BlockedRange::Private),
            ("10.86.0.1", BlockedRange::Private),
            ("172.16.0.1", BlockedRange::Private),
            ("172.31.255.255", BlockedRange::Private),
            ("192.168.13.1", BlockedRange::Private),
            ("100.64.0.1", BlockedRange::SharedCgnat),
            ("100.100.0.19", BlockedRange::SharedCgnat),
            ("100.127.255.255", BlockedRange::SharedCgnat),
            ("169.254.169.254", BlockedRange::LinkLocal),
            ("169.254.0.1", BlockedRange::LinkLocal),
            ("224.0.0.1", BlockedRange::Multicast),
            ("239.255.255.250", BlockedRange::Multicast),
            ("240.0.0.1", BlockedRange::Reserved),
            ("255.255.255.255", BlockedRange::Reserved),
            ("::1", BlockedRange::Loopback),
            ("::", BlockedRange::Unspecified),
            ("fe80::1", BlockedRange::LinkLocal),
            ("febf::1", BlockedRange::LinkLocal),
            ("fec0::1", BlockedRange::SiteLocal),
            ("fc00::1", BlockedRange::UniqueLocal),
            ("fd12:3456::1", BlockedRange::UniqueLocal),
            ("ff02::1", BlockedRange::Multicast),
            // IPv4-mapped forms of each IPv4 range.
            ("::ffff:127.0.0.1", BlockedRange::Loopback),
            ("::ffff:0.0.0.0", BlockedRange::Unspecified),
            ("::ffff:10.86.0.1", BlockedRange::Private),
            ("::ffff:172.20.0.1", BlockedRange::Private),
            ("::ffff:192.168.1.1", BlockedRange::Private),
            ("::ffff:100.100.0.5", BlockedRange::SharedCgnat),
            ("::ffff:169.254.169.254", BlockedRange::LinkLocal),
            ("::ffff:224.0.0.1", BlockedRange::Multicast),
            ("::ffff:255.255.255.255", BlockedRange::Reserved),
            // IPv4-compatible and NAT64 forms.
            ("::127.0.0.1", BlockedRange::Loopback),
            ("::10.0.0.1", BlockedRange::Private),
            ("64:ff9b::7f00:1", BlockedRange::Loopback),
            ("64:ff9b::a9fe:a9fe", BlockedRange::LinkLocal),
        ];
        for (text, expected) in cases {
            let ip: IpAddr = text.parse().expect("valid ip");
            assert_eq!(classify_ip(ip), Some(*expected), "{text}");
        }
    }

    #[test]
    fn classify_allows_public_addresses_next_to_blocked_ranges() {
        for text in [
            "8.8.8.8",
            "1.1.1.1",
            "93.184.215.14",
            "100.63.255.255",
            "100.128.0.0",
            "172.15.255.255",
            "172.32.0.1",
            "192.169.0.1",
            "169.253.255.255",
            "223.255.255.255",
            "2606:4700:4700::1111",
            "2001:4860:4860::8888",
            "::ffff:8.8.8.8",
            "64:ff9b::808:808",
        ] {
            let ip: IpAddr = text.parse().expect("valid ip");
            assert_eq!(classify_ip(ip), None, "{text} should be allowed");
        }
    }

    #[test]
    fn check_url_refuses_internal_literals_in_every_spelling() {
        let guard = FetchGuard::new(policy(false, Vec::new()));
        for url in [
            "http://127.0.0.1/",
            "http://2130706433/",
            "http://0x7f.1/",
            "http://0x7f000001/",
            "http://0177.0.0.1/",
            "http://017700000001/",
            "http://127.1/",
            "http://0/",
            "http://0.0.0.0:8421/",
            "http://[::1]/",
            "http://[::]/",
            "http://[::ffff:127.0.0.1]/",
            "http://[::ffff:7f00:1]/",
            "http://[::ffff:a9fe:a9fe]/",
            "http://169.254.169.254/latest/meta-data/",
            "http://0xa9.0xfe.0xa9.0xfe/",
            "http://2852039166/",
            "http://100.100.0.19:8731/",
            "https://100.100.0.23:8450/",
            "http://10.86.0.1/",
            "http://012.0x56.0.1/",
            "http://192.168.13.1/",
            "http://172.16.5.4/",
            "http://[fd00::1]/",
            "http://[fe80::1]/",
            "http://[ff02::1]/",
            "http://255.255.255.255/",
            "http://localhost/",
            "http://LOCALHOST./",
            "http://api.localhost:8080/",
        ] {
            let result = check(url, &guard);
            assert!(result.is_err(), "{url} should be refused");
        }
    }

    #[test]
    fn check_url_refuses_non_http_schemes_and_passes_public_hosts() {
        let guard = FetchGuard::new(policy(false, Vec::new()));
        assert!(check("file:///etc/passwd", &guard).is_err());
        assert!(check("ftp://example.com/", &guard).is_err());
        assert!(check("gopher://example.com/", &guard).is_err());
        assert!(check("https://example.com/docs", &guard).is_ok());
        assert!(check("https://93.184.215.14/", &guard).is_ok());
        assert!(check("https://[2606:4700:4700::1111]/", &guard).is_ok());
    }

    #[test]
    fn check_resolved_refuses_a_name_when_any_answer_is_internal() {
        let guard = FetchGuard::new(policy(false, Vec::new()));
        let public: SocketAddr = "93.184.215.14:0".parse().unwrap();
        let private: SocketAddr = "10.0.0.5:0".parse().unwrap();
        let cgnat: SocketAddr = "100.100.0.19:0".parse().unwrap();
        let mapped: SocketAddr = "[::ffff:127.0.0.1]:0".parse().unwrap();
        assert!(guard.check_resolved("example.com", &[public]).is_ok());
        assert!(guard
            .check_resolved("rebind.example", &[public, private])
            .is_err());
        assert!(guard.check_resolved("mesh.example", &[cgnat]).is_err());
        assert!(guard.check_resolved("mapped.example", &[mapped]).is_err());
    }

    #[test]
    fn loopback_opt_in_covers_only_names_spelled_as_loopback() {
        let guard = FetchGuard::new(policy(true, Vec::new()));
        let v4: SocketAddr = "127.0.0.1:0".parse().unwrap();
        let v6: SocketAddr = "[::1]:0".parse().unwrap();
        let private: SocketAddr = "192.168.1.1:0".parse().unwrap();
        assert!(guard.check_resolved("localhost", &[v6, v4]).is_ok());
        // A public-looking name that resolves to loopback is a rebinding
        // attempt, not a local docs server.
        assert!(guard.check_resolved("evil.example", &[v4]).is_err());
        // The opt-in is for loopback only.
        assert!(guard.check_resolved("localhost", &[private]).is_err());
        assert!(check("http://10.0.0.1/", &guard).is_err());
        assert!(check("http://0.0.0.0/", &guard).is_err());

        let off = FetchGuard::new(policy(false, Vec::new()));
        assert!(off.check_resolved("localhost", &[v4]).is_err());
    }

    #[test]
    fn guarded_resolver_refuses_localhost_unless_opted_in() {
        use reqwest::dns::Resolve;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let resolve = |allow_loopback: bool| {
            let resolver = GuardedResolver(FetchGuard::new(policy(allow_loopback, Vec::new())));
            runtime
                .block_on(resolver.resolve("localhost".parse().expect("name")))
                .map(|addrs| addrs.count())
                .map_err(|error| error.to_string())
        };
        let refused = resolve(false).expect_err("localhost refused by default");
        assert!(refused.contains("loopback"), "{refused}");
        assert!(resolve(true).expect("opted in") > 0);
    }

    #[test]
    fn web_fetch_vets_resolved_addresses_not_just_the_url() {
        // `broadcasthost` passes the URL check (it is a name) and is
        // refused only by the resolver, which proves the client uses it.
        // macOS ships it in /etc/hosts as 255.255.255.255; skip elsewhere.
        use std::net::ToSocketAddrs;
        let in_hosts = ("broadcasthost", 80)
            .to_socket_addrs()
            .is_ok_and(|mut addrs| addrs.any(|a| a.ip() == IpAddr::from([255, 255, 255, 255])));
        if !in_hosts {
            eprintln!("skipped: broadcasthost is not in /etc/hosts here");
            return;
        }
        assert_refused(
            fetch("http://broadcasthost/", &policy(false, Vec::new())),
            "broadcast",
        );
    }

    #[test]
    fn normalize_fetch_url_keeps_http_only_for_loopback_hosts() {
        assert_eq!(
            normalize_fetch_url("http://example.com/a")
                .unwrap()
                .as_str(),
            "https://example.com/a"
        );
        assert_eq!(
            normalize_fetch_url("http://localhost:8000/")
                .unwrap()
                .as_str(),
            "http://localhost:8000/"
        );
        assert_eq!(
            normalize_fetch_url("http://127.0.0.1:8000/")
                .unwrap()
                .as_str(),
            "http://127.0.0.1:8000/"
        );
        // host_str() of an IPv6 literal is "[::1]", so a string compare
        // against "::1" never matched; the check uses the parsed host.
        assert_eq!(
            normalize_fetch_url("http://[::1]:8000/").unwrap().as_str(),
            "http://[::1]:8000/"
        );
    }

    #[test]
    fn web_fetch_refuses_loopback_by_default_in_every_spelling() {
        let server = secret_server();
        let port = server.port();
        let default = policy(false, Vec::new());
        for url in [
            format!("http://127.0.0.1:{port}/"),
            format!("http://2130706433:{port}/"),
            format!("http://0x7f.1:{port}/"),
            format!("http://0177.0.0.1:{port}/"),
            format!("http://[::ffff:127.0.0.1]:{port}/"),
            format!("http://localhost:{port}/"),
        ] {
            assert_refused(fetch(&url, &default), "loopback");
        }
    }

    #[test]
    fn web_fetch_refuses_a_redirect_into_loopback() {
        let internal = secret_server();
        let port = internal.port();
        for target in [
            format!("http://127.0.0.1:{port}/secret"),
            format!("http://2130706433:{port}/secret"),
            format!("http://[::ffff:127.0.0.1]:{port}/secret"),
            format!("http://localhost:{port}/secret"),
        ] {
            let public = spawn_server(redirect_to(target.clone()));
            let result = fetch(
                &format!("http://127.0.0.1:{}/start", public.port()),
                &policy(false, vec![public]),
            );
            assert_refused(result, "loopback");
        }
    }

    #[test]
    fn web_fetch_refuses_a_redirect_into_mesh_lan_or_metadata() {
        // The guard refuses these before connecting, so no request leaves
        // the machine.
        for (target, needle) in [
            ("http://100.100.0.19:8731/v1/models", "CGNAT"),
            ("http://10.86.0.1/", "RFC 1918"),
            ("http://169.254.169.254/latest/meta-data/", "link-local"),
            ("http://[::ffff:169.254.169.254]/", "link-local"),
            ("http://[fd00::1]/", "unique-local"),
        ] {
            let public = spawn_server(redirect_to(target.to_string()));
            let result = fetch(
                &format!("http://127.0.0.1:{}/start", public.port()),
                &policy(false, vec![public]),
            );
            match result {
                Ok(output) => panic!("redirect to {target} followed: {output}"),
                Err(error) => assert!(error.contains(needle), "{target}: {error}"),
            }
        }
    }

    #[test]
    fn web_fetch_does_not_follow_a_redirect_to_a_non_http_scheme() {
        // reqwest stops at a redirect to a scheme it cannot fetch and
        // returns the 3xx itself (reqwest 0.12.28); the policy never sees it.
        let public = spawn_server(redirect_to("file:///etc/passwd".to_string()));
        let output = fetch(
            &format!("http://127.0.0.1:{}/start", public.port()),
            &policy(false, vec![public]),
        )
        .expect("3xx returned as is");
        assert_eq!(output["code"], 302);
        assert_eq!(output["bytes"], 0);
    }

    #[test]
    fn web_fetch_follows_redirects_between_allowed_servers() {
        // Control for the redirect tests: with both servers allowed, the
        // same redirect is followed, so the refusals above come from the
        // guard and not from the test servers.
        let internal = secret_server();
        let public = spawn_server(redirect_to(format!(
            "http://127.0.0.1:{}/secret",
            internal.port()
        )));
        let output = fetch(
            &format!("http://127.0.0.1:{}/start", public.port()),
            &policy(false, vec![public, internal]),
        )
        .expect("redirect between allowed servers");
        assert!(output["result"]
            .as_str()
            .unwrap()
            .contains("INTERNAL-SECRET-4242"));
    }

    #[test]
    fn loopback_opt_in_allows_local_fetches_and_local_redirects() {
        let internal = secret_server();
        let port = internal.port();
        let opt_in = policy(true, Vec::new());
        for url in [
            format!("http://127.0.0.1:{port}/"),
            format!("http://localhost:{port}/"),
        ] {
            let output = fetch(&url, &opt_in).expect("opted-in loopback fetch");
            assert!(output["result"]
                .as_str()
                .unwrap()
                .contains("INTERNAL-SECRET-4242"));
        }
        let local = spawn_server(redirect_to(format!("http://localhost:{port}/secret")));
        let output = fetch(&format!("http://127.0.0.1:{}/start", local.port()), &opt_in)
            .expect("loopback-to-loopback redirect");
        assert!(output["result"]
            .as_str()
            .unwrap()
            .contains("INTERNAL-SECRET-4242"));
    }

    #[test]
    fn loopback_opt_in_still_refuses_a_redirect_from_a_public_server() {
        let internal = secret_server();
        let public = spawn_server(redirect_to(format!(
            "http://127.0.0.1:{}/secret",
            internal.port()
        )));
        let result = fetch(
            &format!("http://127.0.0.1:{}/start", public.port()),
            &policy(true, vec![public]),
        );
        assert_refused(result, "loopback");
    }

    #[test]
    fn body_cap_default_is_between_two_and_four_mib() {
        assert!((2 * 1024 * 1024..=4 * 1024 * 1024).contains(&MAX_FETCH_BODY_BYTES));
    }

    #[test]
    fn web_fetch_stops_reading_at_the_body_cap() {
        let body = "x".repeat(1024 * 1024);
        let server = spawn_server(Arc::new(move |_| ok_text(&body)));
        let capped = FetchPolicy {
            max_body_bytes: 64 * 1024,
            ..policy(false, Vec::new())
        };
        let capped = FetchPolicy {
            exempt: vec![server],
            ..capped
        };
        let output =
            fetch(&format!("http://127.0.0.1:{}/", server.port()), &capped).expect("capped fetch");
        assert_eq!(output["bytes"], 64 * 1024);
        assert!(output["result"].as_str().unwrap().contains("truncated"));
    }

    #[test]
    fn web_fetch_stops_at_the_default_cap_on_a_chunked_body() {
        // Chunked, so there is no Content-Length to refuse up front; the
        // server sends more than the cap and the client must stop reading.
        let server = spawn_server(Arc::new(|_| {
            let mut out = b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n\
                            Transfer-Encoding: chunked\r\n\r\n"
                .to_vec();
            let chunk = vec![b'y'; 64 * 1024];
            for _ in 0..((MAX_FETCH_BODY_BYTES / chunk.len()) + 16) {
                out.extend_from_slice(format!("{:x}\r\n", chunk.len()).as_bytes());
                out.extend_from_slice(&chunk);
                out.extend_from_slice(b"\r\n");
            }
            out
        }));
        let output = fetch(
            &format!("http://127.0.0.1:{}/", server.port()),
            &policy(false, vec![server]),
        )
        .expect("capped fetch");
        assert_eq!(output["bytes"], MAX_FETCH_BODY_BYTES);
    }

    #[test]
    fn web_fetch_small_body_is_not_marked_truncated() {
        let server = secret_server();
        let output = fetch(
            &format!("http://127.0.0.1:{}/", server.port()),
            &policy(false, vec![server]),
        )
        .expect("fetch");
        assert_eq!(output["bytes"], "INTERNAL-SECRET-4242".len());
        assert!(!output["result"].as_str().unwrap().contains("truncated"));
    }
}
