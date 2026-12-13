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
const RATE: usize = 48_000; // clean-up works at 48 kHz, RNNoise's native rate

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

// A unique scratch file in the system temp folder.
fn temp_path(ext: &str) -> PathBuf {
    static RUN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = RUN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!("voxrust-{}-{n}.{ext}", std::process::id()))
}

// A multipart form: its text fields, and its "file" field as (safe extension, bytes).
struct Upload {
    fields: std::collections::HashMap<String, String>,
    file: Option<(String, Vec<u8>)>,
}

async fn read_form(mut form: Multipart) -> Result<Upload, Response> {
    let mut u = Upload { fields: Default::default(), file: None };
    while let Some(field) = form.next_field().await.map_err(|e| fail(StatusCode::BAD_REQUEST, e))? {
        let name = field.name().unwrap_or_default().to_string();
        if name == "file" {
            let ext = field
                .file_name()
                .and_then(|f| std::path::Path::new(f).extension())
                .map(|e| e.to_string_lossy().to_lowercase())
                .filter(|e| e.len() <= 5 && e.chars().all(|c| c.is_ascii_alphanumeric()))
                .unwrap_or_else(|| "wav".into());
            let bytes = field.bytes().await.map_err(|e| fail(StatusCode::BAD_REQUEST, e))?;
            if !bytes.is_empty() {
                u.file = Some((ext, bytes.to_vec()));
            }
        } else {
            u.fields.insert(name, field.text().await.unwrap_or_default());
        }
    }
    Ok(u)
}

// ---------- recording clean-up: the clone copies the room along with the voice ----------

#[derive(Clone, Copy, PartialEq)]
enum Denoise {
    Off,
    Light,  // ffmpeg FFT denoise, gentle 12 dB
    Strong, // FFT denoise, then RNNoise, a neural noise suppressor trained on speech
    Max,    // stronger FFT denoise, RNNoise, then duck what it hears as non-speech by 24 dB
}

struct CleanOpts {
    denoise: Denoise,
    rumble: bool,
    level: bool,
    trim: bool,
}

struct Cleaned {
    samples: Vec<f32>,
    gap_before: f32,
    gap_after: f32,
}

// Decode any audio file to 48 kHz mono floats, through optional ffmpeg filters.
async fn decode(input: &std::path::Path, filters: &[&str]) -> Result<Vec<f32>, String> {
    let mut cmd = tokio::process::Command::new("ffmpeg");
    cmd.args(["-v", "error", "-t", "60", "-i"]).arg(input).args(["-ac", "1", "-ar", "48000"]);
    if !filters.is_empty() {
        cmd.arg("-af").arg(filters.join(","));
    }
    let out = cmd.args(["-f", "f32le", "pipe:1"]).output().await.map_err(|_| "Clean-up needs ffmpeg on your PATH".to_string())?;
    if !out.status.success() {
        return Err(format!("Couldn't read that recording: {}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    let x: Vec<f32> = out.stdout.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    if x.len() < RATE {
        return Err("The recording is shorter than a second".into());
    }
    Ok(x)
}

// 10 ms frame levels in dBFS.
fn frame_db(x: &[f32], n: usize) -> Vec<f32> {
    x.chunks_exact(n).map(|c| 10.0 * (c.iter().map(|v| v * v).sum::<f32>() / n as f32).max(1e-12).log10()).collect()
}

// The noise floor: the level of the quietest 10% of the recording.
fn noise_floor_db(x: &[f32]) -> f32 {
    let mut d = frame_db(x, RATE / 100);
    if d.is_empty() {
        return -120.0;
    }
    d.sort_by(f32::total_cmp);
    d[d.len() / 10]
}

// Speech level: the energy average of frames within 30 dB of the loudest.
fn speech_db(x: &[f32]) -> f32 {
    let d = frame_db(x, RATE / 100);
    let Some(peak) = d.iter().copied().reduce(f32::max) else { return -120.0 };
    let voiced: Vec<f32> = d.into_iter().filter(|v| *v > peak - 30.0).collect();
    10.0 * (voiced.iter().map(|v| 10f32.powf(v / 10.0)).sum::<f32>() / voiced.len() as f32).log10()
}

// How far the background sits below the voice, in dB: higher is cleaner. Unaffected by overall gain.
fn noise_gap_db(x: &[f32]) -> f32 {
    speech_db(x) - noise_floor_db(x)
}

fn rnnoise(x: &[f32], gate: bool) -> Vec<f32> {
    use nnnoiseless::DenoiseState;
    const F: usize = DenoiseState::FRAME_SIZE;
    let mut st = DenoiseState::new();
    let (mut inp, mut out) = ([0f32; F], [0f32; F]);
    let (mut y, mut gain, mut hold) = (Vec::with_capacity(x.len()), 1f32, 0u32);
    for c in x.chunks(F) {
        inp.fill(0.0);
        inp.iter_mut().zip(c).for_each(|(d, s)| *d = s * 32768.0); // RNNoise works in 16-bit scale
        let speech = st.process_frame(&mut out, &inp);
        // hold the gate open 300 ms after speech so word endings and breaths aren't cut
        hold = if speech > 0.5 { 30 } else { hold.saturating_sub(1) };
        let target = if gate && hold == 0 { 0.063 } else { 1.0 };
        for v in &out[..c.len()] {
            gain += (target - gain) * if target > gain { 0.01 } else { 0.0005 }; // fast open, slow close
            y.push(v / 32768.0 * gain);
        }
    }
    y
}

// Cut leading and trailing silence, keeping 200 ms either side.
fn trim_silence(x: &[f32]) -> Vec<f32> {
    let n = RATE / 100;
    let d = frame_db(x, n);
    let Some(peak) = d.iter().copied().reduce(f32::max) else { return x.to_vec() };
    let loud = |v: &f32| *v > (peak - 35.0).max(-55.0);
    let (Some(first), Some(last)) = (d.iter().position(loud), d.iter().rposition(loud)) else { return x.to_vec() };
    x[first.saturating_sub(20) * n..((last + 21) * n).min(x.len())].to_vec()
}

// Bring speech to about -20 dBFS RMS, the level cloning guides suggest, with peaks kept under -1 dBFS.
fn level(x: &mut [f32]) {
    if x.len() < RATE / 100 {
        return;
    }
    let speech_db = speech_db(x);
    let peak = x.iter().fold(0f32, |p, v| p.max(v.abs()));
    let gain = 10f32.powf((-20.0 - speech_db) / 20.0).min(0.89 / peak.max(1e-9));
    x.iter_mut().for_each(|v| *v *= gain);
}

fn wav16(x: &[f32], rate: u32) -> Vec<u8> {
    let len = (x.len() * 2) as u32;
    let mut w = Vec::with_capacity(44 + x.len() * 2);
    w.extend(b"RIFF");
    w.extend((36 + len).to_le_bytes());
    w.extend(b"WAVEfmt ");
    w.extend(16u32.to_le_bytes());
    w.extend([1u16, 1].iter().flat_map(|v| v.to_le_bytes())); // PCM, mono
    w.extend(rate.to_le_bytes());
    w.extend((rate * 2).to_le_bytes());
    w.extend([2u16, 16].iter().flat_map(|v| v.to_le_bytes())); // block align, bits
    w.extend(b"data");
    w.extend(len.to_le_bytes());
    w.extend(x.iter().flat_map(|v| ((v.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes()));
    w
}

async fn clean_recording(input: &std::path::Path, o: &CleanOpts) -> Result<Cleaned, String> {
    let mut filters = vec![];
    if o.rumble {
        filters.push("highpass=f=80");
    }
    // FFT spectral denoise first (good on steady hiss and hum), then RNNoise (good on noise that changes)
    filters.extend(match o.denoise {
        Denoise::Off => None,
        Denoise::Light | Denoise::Strong => Some("afftdn=nr=12:nf=-40:tn=1"),
        Denoise::Max => Some("afftdn=nr=20:nf=-35:tn=1"),
    });
    let raw = decode(input, &[]).await?;
    let gap_before = noise_gap_db(&raw);
    let mut x = if filters.is_empty() { raw } else { decode(input, &filters).await? };
    if matches!(o.denoise, Denoise::Strong | Denoise::Max) {
        let gate = o.denoise == Denoise::Max;
        x = tokio::task::spawn_blocking(move || rnnoise(&x, gate)).await.map_err(|e| e.to_string())?;
    }
    if o.trim {
        x = trim_silence(&x);
    }
    if o.level {
        level(&mut x);
    }
    Ok(Cleaned { gap_after: noise_gap_db(&x), gap_before, samples: x })
}

// Preview: returns the cleaned recording as WAV, with how far the noise sits below the voice before and after.
async fn clean_preview(form: Multipart) -> Response {
    let u = match read_form(form).await {
        Ok(u) => u,
        Err(r) => return r,
    };
    let Some((ext, bytes)) = u.file else { return fail(StatusCode::BAD_REQUEST, "Choose an audio file") };
    let on = |k: &str| u.fields.get(k).is_some_and(|v| v == "true");
    let opts = CleanOpts {
        denoise: match u.fields.get("denoise").map(String::as_str) {
            Some("off") => Denoise::Off,
            Some("light") => Denoise::Light,
            Some("max") => Denoise::Max,
            _ => Denoise::Strong,
        },
        rumble: on("rumble"),
        level: on("level"),
        trim: on("trim"),
    };
    let tmp = temp_path(&ext);
    if let Err(e) = tokio::fs::write(&tmp, &bytes).await {
        return fail(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    let result = clean_recording(&tmp, &opts).await;
    let _ = tokio::fs::remove_file(&tmp).await;
    match result {
        Ok(c) => (
            [
                ("content-type", "audio/wav".to_string()),
                ("x-noise-gap-before", format!("{:.1}", c.gap_before)),
                ("x-noise-gap-after", format!("{:.1}", c.gap_after)),
            ],
            wav16(&c.samples, RATE as u32),
        )
            .into_response(),
        Err(e) => fail(StatusCode::UNPROCESSABLE_ENTITY, e),
    }
}

// Clones the uploaded file as is: the studio sends the cleaned preview, so what you heard is what's cloned.
async fn clone_voice(State(app): Shared, form: Multipart) -> Response {
    let u = match read_form(form).await {
        Ok(u) => u,
        Err(r) => return r,
    };
    let name = u.fields.get("name").map(|s| s.trim().to_string()).unwrap_or_default();
    if !valid_name(&name) {
        return fail(StatusCode::BAD_REQUEST, "Name: 1-40 letters, digits, - or _");
    }
    let Some((ext, bytes)) = u.file else {
        return fail(StatusCode::BAD_REQUEST, "Choose an audio file");
    };
    let tmp = temp_path(&ext);
    if let Err(e) = tokio::fs::write(&tmp, &bytes).await {
        return fail(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    let out = tokio::process::Command::new(app.engine_exe())
        .arg("export-voice")
        .arg(&tmp)
        .arg(app.voice_path(&name))
        .output()
        .await;
    let _ = tokio::fs::remove_file(&tmp).await;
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
    let out = temp_path("wav");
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
        .route("/api/clean", post(clean_preview))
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

    fn rms_db(x: &[f32]) -> f32 {
        10.0 * (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).log10()
    }
    fn tone(secs: f32, amp: f32) -> Vec<f32> {
        (0..(secs * RATE as f32) as usize).map(|i| amp * (i as f32 * 220.0 * std::f32::consts::TAU / RATE as f32).sin()).collect()
    }
    fn hiss(secs: f32, amp: f32) -> Vec<f32> {
        let mut s = 1u32; // deterministic white noise
        (0..(secs * RATE as f32) as usize)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                amp * ((s >> 8) as f32 / (1 << 23) as f32 - 1.0)
            })
            .collect()
    }

    #[test]
    fn rnnoise_reduces_hiss_and_gate_silences_it() {
        let x = hiss(3.0, 0.01); // -45 dBFS of hiss, no speech
        let settled = |y: Vec<f32>| rms_db(&y[2 * RATE..]); // after RNNoise and the gate have adapted
        assert!(settled(rnnoise(&x, false)) < rms_db(&x));
        assert!(settled(rnnoise(&x, true)) < rms_db(&x) - 20.0);
    }

    #[test]
    fn trims_silence_with_padding() {
        let x = [vec![0.0; RATE], tone(1.0, 0.3), vec![0.0; RATE]].concat();
        let y = trim_silence(&x);
        assert!((y.len() as f32 / RATE as f32 - 1.4).abs() < 0.05, "{}", y.len());
    }

    #[test]
    fn levels_speech_to_minus_20_without_clipping() {
        let mut x = tone(1.0, 0.01);
        level(&mut x);
        assert!((rms_db(&x) + 20.0).abs() < 0.5);
        let mut loud = [tone(0.1, 0.99), tone(1.0, 0.001)].concat();
        level(&mut loud);
        assert!(loud.iter().all(|v| v.abs() <= 0.891));
    }

    #[test]
    fn noise_floor_and_wav() {
        let x = [hiss(1.0, 0.001), tone(1.0, 0.3)].concat();
        assert!(noise_floor_db(&x) < -60.0);
        let louder: Vec<f32> = x.iter().map(|v| v * 2.0).collect();
        assert!((noise_gap_db(&x) - noise_gap_db(&louder)).abs() < 0.1 && noise_gap_db(&x) > 40.0);
        let w = wav16(&x, RATE as u32);
        assert_eq!(&w[36..40], b"data");
        assert_eq!(w.len(), 44 + x.len() * 2);
    }
}
