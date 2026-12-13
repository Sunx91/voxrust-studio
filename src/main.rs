//! VoxRust Studio: a web UI over Kyutai's pocket-tts engine (bin/pocket-tts.exe), which it runs
//! on 127.0.0.1:8001. Voices live in voices/<name>.safetensors.
use axum::{
    Json, Router,
    extract::{ConnectInfo, DefaultBodyLimit, Multipart, Path, State},
    http::{StatusCode, header},
    response::{Html, IntoResponse, Response},
    routing::{delete, get, post},
};
use std::{net::SocketAddr, path::PathBuf, sync::Arc, time::Duration};

const PORT: u16 = 8000;
const ENGINE: &str = "http://127.0.0.1:8001";
const MAX_TEXT: usize = 5000;
// The clone copies the room along with the voice, so clean the recording before cloning:
// cut rumble below 70 Hz, then FFT denoise (gentle 12 dB, tracking the noise as it changes).
const DENOISE: &str = "highpass=f=70,afftdn=nr=12:nf=-40:tn=1";

struct App {
    root: PathBuf,
    http: reqwest::Client,
}
type Shared = State<Arc<App>>;

fn fail(code: StatusCode, msg: impl ToString) -> Response {
    (code, msg.to_string()).into_response()
}

// Voice names become file names, so keep them to a safe alphabet.
fn valid_name(name: &str) -> bool {
    (1..=40).contains(&name.len()) && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

// The engine streams WAV with placeholder sizes in its 44-byte header; fix them once complete.
fn fix_wav_sizes(mut wav: Vec<u8>) -> Vec<u8> {
    if wav.len() >= 44 && &wav[..4] == b"RIFF" && &wav[36..40] == b"data" {
        let n = wav.len() as u32;
        wav[4..8].copy_from_slice(&(n - 8).to_le_bytes());
        wav[40..44].copy_from_slice(&(n - 44).to_le_bytes());
    }
    wav
}

impl App {
    fn engine_exe(&self) -> PathBuf {
        self.root.join("bin").join("pocket-tts.exe")
    }
    fn voice_path(&self, name: &str) -> PathBuf {
        self.root.join("voices").join(format!("{name}.safetensors"))
    }
}

async fn list_voices(State(app): Shared) -> Response {
    let mut names = vec![];
    if let Ok(mut dir) = tokio::fs::read_dir(app.root.join("voices")).await {
        while let Ok(Some(entry)) = dir.next_entry().await {
            let path = entry.path();
            if path.extension().is_some_and(|e| e == "safetensors") {
                names.extend(path.file_stem().map(|s| s.to_string_lossy().into_owned()));
            }
        }
    }
    names.sort();
    Json(names).into_response()
}

async fn clone_voice(State(app): Shared, mut form: Multipart) -> Response {
    let (mut name, mut upload, mut clean) = (String::new(), None, false);
    while let Ok(Some(field)) = form.next_field().await {
        match field.name() {
            Some("name") => name = field.text().await.unwrap_or_default().trim().to_string(),
            Some("clean") => clean = field.text().await.unwrap_or_default() == "true",
            Some("file") => {
                let ext = field
                    .file_name()
                    .and_then(|f| std::path::Path::new(f).extension())
                    .map(|e| e.to_string_lossy().to_lowercase())
                    .filter(|e| e.len() <= 5 && e.chars().all(|c| c.is_ascii_alphanumeric()))
                    .unwrap_or_else(|| "wav".into());
                match field.bytes().await {
                    Ok(bytes) => upload = Some((ext, bytes)),
                    Err(e) => return fail(StatusCode::BAD_REQUEST, e),
                }
            }
            _ => {}
        }
    }
    if !valid_name(&name) {
        return fail(StatusCode::BAD_REQUEST, "Name: 1-40 letters, digits, - or _");
    }
    let Some((ext, bytes)) = upload.filter(|(_, b)| !b.is_empty()) else {
        return fail(StatusCode::BAD_REQUEST, "Choose an audio file");
    };
    let tmp = app.root.join("voices").join(format!("{name}.upload.{ext}"));
    if let Err(e) = tokio::fs::write(&tmp, &bytes).await {
        return fail(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    let cleaned = app.root.join("voices").join(format!("{name}.clean.wav"));
    let source = if clean {
        let ffmpeg = tokio::process::Command::new("ffmpeg")
            .args(["-y", "-loglevel", "error", "-i"])
            .arg(&tmp)
            .args(["-af", DENOISE, "-ac", "1"])
            .arg(&cleaned)
            .output()
            .await;
        match ffmpeg {
            Ok(o) if o.status.success() => &cleaned,
            Ok(o) => {
                let _ = tokio::fs::remove_file(&tmp).await;
                return fail(StatusCode::UNPROCESSABLE_ENTITY, format!("Clean-up failed: {}", String::from_utf8_lossy(&o.stderr).trim()));
            }
            Err(_) => {
                let _ = tokio::fs::remove_file(&tmp).await;
                return fail(StatusCode::INTERNAL_SERVER_ERROR, "Clean-up needs ffmpeg on PATH (or untick it)");
            }
        }
    } else {
        &tmp
    };
    let out = tokio::process::Command::new(app.engine_exe())
        .arg("export-voice")
        .arg(source)
        .arg(app.voice_path(&name))
        .output()
        .await;
    let _ = tokio::fs::remove_file(&tmp).await;
    let _ = tokio::fs::remove_file(&cleaned).await;
    match out {
        Ok(o) if o.status.success() => Json(name).into_response(),
        Ok(o) => {
            let log = String::from_utf8_lossy(&o.stderr);
            let msg = log.lines().rev().find(|l| l.contains("ERROR")).unwrap_or("Cloning failed");
            fail(StatusCode::UNPROCESSABLE_ENTITY, msg)
        }
        Err(e) => fail(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn delete_voice(State(app): Shared, Path(name): Path<String>) -> Response {
    if !valid_name(&name) {
        return fail(StatusCode::BAD_REQUEST, "bad name");
    }
    match tokio::fs::remove_file(app.voice_path(&name)).await {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(e) => fail(StatusCode::NOT_FOUND, e),
    }
}

// Only the engine (on this PC) may fetch voice files; other devices on the Wi-Fi may not.
async fn voice_file(
    State(app): Shared,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    Path((name, _version)): Path<(String, String)>,
) -> Response {
    if !peer.ip().is_loopback() {
        return fail(StatusCode::FORBIDDEN, "forbidden");
    }
    if !valid_name(&name) {
        return fail(StatusCode::BAD_REQUEST, "bad name");
    }
    match tokio::fs::read(app.voice_path(&name)).await {
        Ok(bytes) => bytes.into_response(),
        Err(e) => fail(StatusCode::NOT_FOUND, e),
    }
}

#[derive(serde::Deserialize)]
struct TtsRequest {
    text: String,
    voice: Option<String>,
    /// Sampling temperature; the engine's default is 0.3, higher reads livelier. Only the CLI takes it.
    temperature: Option<f32>,
}

// One-shot CLI run, for settings the engine's HTTP API doesn't take. Loads the model each time (~2 s).
async fn tts_cli(app: &App, text: &str, voice: Option<&str>, temperature: f32) -> Response {
    static RUN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = RUN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let out = std::env::temp_dir().join(format!("voxrust-{}-{n}.wav", std::process::id()));
    let mut cmd = tokio::process::Command::new(app.engine_exe());
    // `--flag=value` so a script line that starts with "-" can't be read as a flag
    cmd.args(["generate", "-q"]).arg(format!("--temperature={temperature}")).arg(format!("--text={text}")).arg("--output-path").arg(&out);
    if let Some(name) = voice {
        cmd.arg("--voice").arg(app.voice_path(name));
    }
    let run = cmd.output().await;
    let wav = tokio::fs::read(&out).await;
    let _ = tokio::fs::remove_file(&out).await;
    match (run, wav) {
        (Ok(o), Ok(wav)) if o.status.success() => ([(header::CONTENT_TYPE, "audio/wav")], wav).into_response(),
        (Ok(o), _) => {
            let log = String::from_utf8_lossy(&o.stderr);
            fail(StatusCode::BAD_GATEWAY, log.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("Engine failed"))
        }
        (Err(e), _) => fail(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn tts(State(app): Shared, Json(req): Json<TtsRequest>) -> Response {
    let text = req.text.trim().to_string();
    if text.is_empty() || text.len() > MAX_TEXT {
        return fail(StatusCode::BAD_REQUEST, format!("Text must be 1-{MAX_TEXT} characters"));
    }
    let voice = req.voice.filter(|v| !v.is_empty());
    if let Some(t) = req.temperature {
        if !(0.05..=1.5).contains(&t) {
            return fail(StatusCode::BAD_REQUEST, "Temperature must be 0.05-1.5");
        }
        if voice.as_deref().is_some_and(|v| !valid_name(v)) {
            return fail(StatusCode::BAD_REQUEST, "bad voice");
        }
        if let Some(v) = &voice
            && tokio::fs::metadata(app.voice_path(v)).await.is_err()
        {
            return fail(StatusCode::NOT_FOUND, "Voice not found");
        }
        return tts_cli(&app, &text, voice.as_deref(), t).await;
    }
    let mut form = reqwest::multipart::Form::new().text("text", text);
    if let Some(name) = voice {
        if !valid_name(&name) {
            return fail(StatusCode::BAD_REQUEST, "bad voice");
        }
        let Ok(meta) = tokio::fs::metadata(app.voice_path(&name)).await else {
            return fail(StatusCode::NOT_FOUND, "Voice not found");
        };
        // The engine caches voices by URL; the mtime in the path makes a re-cloned voice a new URL.
        let version = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_secs());
        form = form.text("voice_url", format!("http://127.0.0.1:{PORT}/voice/{name}/{version}.safetensors"));
    }
    let resp = match app.http.post(format!("{ENGINE}/tts")).multipart(form).send().await {
        Ok(r) => r,
        Err(_) => return fail(StatusCode::SERVICE_UNAVAILABLE, "Engine not running yet"),
    };
    let status = resp.status();
    match resp.bytes().await {
        Ok(body) if status.is_success() => {
            ([(header::CONTENT_TYPE, "audio/wav")], fix_wav_sizes(body.to_vec())).into_response()
        }
        Ok(body) => fail(StatusCode::BAD_GATEWAY, String::from_utf8_lossy(&body)),
        Err(e) => fail(StatusCode::BAD_GATEWAY, e),
    }
}

#[tokio::main]
async fn main() {
    let root = std::env::current_dir().expect("current dir");
    std::fs::create_dir_all(root.join("voices")).expect("create voices/");
    // The engine reads HF_TOKEN (needed for the gated voice-cloning weights), not the token file.
    if std::env::var_os("HF_TOKEN").is_none() {
        let token_file = std::env::home_dir().unwrap_or_default().join(".cache/huggingface/token");
        if let Ok(token) = std::fs::read_to_string(token_file) {
            unsafe { std::env::set_var("HF_TOKEN", token.trim()) }; // single-threaded at this point
        }
    }
    let app = Arc::new(App { root, http: reqwest::Client::new() });

    let mut engine = tokio::process::Command::new(app.engine_exe())
        .args(["serve", "--host", "127.0.0.1", "--port", "8001"])
        .kill_on_drop(true)
        .spawn()
        .expect("start bin/pocket-tts.exe (run from the project folder)");

    let router = Router::new()
        .route("/", get(|| async { Html(include_str!("index.html")) }))
        .route("/api/voices", get(list_voices).post(clone_voice))
        .route("/api/voices/{name}", delete(delete_voice))
        .route("/api/tts", post(tts))
        .route("/voice/{name}/{version}", get(voice_file))
        .layer(DefaultBodyLimit::max(50 * 1024 * 1024))
        .with_state(app.clone());

    // Bound on all interfaces so a phone on the same Wi-Fi can use it; there is no login.
    let listener = tokio::net::TcpListener::bind(("0.0.0.0", PORT)).await.expect("port 8000 in use");
    println!("VoxRust Studio: http://localhost:{PORT}  (phone on same Wi-Fi: http://<this PC's IP>:{PORT})");
    tokio::spawn(async move {
        for _ in 0..240 {
            if app.http.get(format!("{ENGINE}/health")).send().await.is_ok() {
                return println!("Engine ready.");
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        eprintln!("Engine did not start; check the log above.");
    });
    axum::serve(listener, router.into_make_service_with_connect_info::<SocketAddr>())
        .with_graceful_shutdown(async { tokio::signal::ctrl_c().await.ok(); })
        .await
        .expect("server");
    let _ = engine.kill().await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert!(valid_name("me") && valid_name("my-voice_2"));
        assert!(!valid_name("") && !valid_name("../x") && !valid_name("a b") && !valid_name(&"a".repeat(41)));
    }

    #[test]
    fn wav_sizes() {
        let mut wav = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
        wav.resize(36, 0);
        wav.extend_from_slice(b"data\xff\xff\xff\xff");
        wav.extend_from_slice(&[1, 2, 3, 4]);
        let wav = fix_wav_sizes(wav);
        assert_eq!(u32::from_le_bytes(wav[4..8].try_into().unwrap()), 40);
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()), 4);
    }
}
