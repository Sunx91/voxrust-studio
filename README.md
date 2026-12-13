<div align="center">

<img src="assets/logo.svg" width="64" height="64" alt="">

# VoxRust Studio

**Your voice, on every short you write.**

Record 30 seconds on your phone. VoxRust Studio clones it, reads your script paragraph by paragraph, and exports a WAV mastered to −14 LUFS. Everything runs on your PC, with no GPU and no cloud account.

![Rust](https://img.shields.io/badge/Rust-2024-13202b?logo=rust&logoColor=f59f00)
![axum](https://img.shields.io/badge/axum-0.8-13202b)
![Pocket TTS](https://img.shields.io/badge/TTS-Kyutai%20Pocket%20TTS-13202b)
![CPU only](https://img.shields.io/badge/runs%20on-CPU%20only-2f9e44)

[Run it](#run-it-on-windows) · [How it works](#from-phone-memo-to-finished-voice-over) · [Under the hood](#under-the-hood)

<br>

<img src="assets/studio.png" alt="VoxRust Studio: a three-paragraph script with Funny and Dramatic deliveries, the voice list and clone form on the left, and a digital mixer console with a spectrum display, 12-band graphic EQ and rotary channel knobs on the right" width="100%">

</div>

## Built like a desk, not a form

| | |
|---|---|
| **Paragraph by paragraph** | Each paragraph generates on its own. Rewrite one line and only that line regenerates. Edited paragraphs are flagged so nothing stale slips into the export. |
| **A digital mixer console** | A live spectrum with the EQ curve drawn over it, an LED meter with peak hold, a 12-band graphic EQ (63 Hz to 10 kHz), and rotary knobs for pitch, low cut, bass, presence, air, compression and room. Drag, scroll or use the arrow keys. |
| **FX and scenes** | Drive, Radio, Robot, Doubler and Echo units, plus ten scenes that also shape the EQ: Clean, Studio recorded, Podcast, Radio DJ, Phone call, Megaphone, Robot, Monster, Announcer and Cave. Everything plays live through one Web Audio chain. |
| **Delivery per paragraph** | Natural, Funny, Hype, Dramatic, Calm or Storyteller. A delivery sets how lively the engine reads (its sampling temperature), the beats between sentences and before the punchline, and the pace. |
| **Delivery takes** | Clone extra recordings of the same voice, like yourself telling a joke, as its Funny or Hype take. Paragraphs with that delivery use the take, because a clone copies how you spoke in the clip. |
| **Speed without chipmunks** | A master speed control from 0.7× to 1.4× that keeps the pitch (WSOLA time-stretch), and re-voices finished paragraphs without calling the engine again. |
| **Timing marks** | Type `[pause]`, `[pause 1.5]` or `[beat]` anywhere in the script, or insert them from the toolbar. |
| **Mastered for shorts** | Exports a 48 kHz 24-bit WAV, measured with ITU-R BS.1770 and brought to −14 LUFS under a −1 dB ceiling. |
| **Guided voice setup** | A four-step flow for each new voice: upload with recording tips, clean up, name it, then hear a test line in the clone before you use it. |
| **Noise removal before cloning** | The clone copies the room along with the voice, so clean-up runs first: FFT denoise plus RNNoise, a neural noise suppressor, with an optional speech gate. Compare the original and cleaned versions side by side, and see how far the noise sits below your voice before and after. |
| **Write from the couch** | The studio listens on your Wi-Fi, so you can open it on your phone. |

## From phone memo to finished voice-over

1. **Record.** 10 to 30 seconds of you talking, in the energy you use for your shorts. A phone `.m4a` is fine.
2. **Clean.** Pick Light, Strong or Max noise removal, compare before and after, and keep the version that sounds cleanest without sounding thin.
3. **Clone.** Pocket TTS turns the cleaned clip into a small voice file in `voices/` that you reuse for every script, and plays a test line in it.
4. **Write.** Paste the full script. Blank lines split it into paragraphs. Pick a delivery for each one and drop in beats where the timing matters.
5. **Mix.** Recall a scene or shape the sound on the console.
6. **Export.** One click generates anything missing, renders the mix offline and downloads the mastered WAV.

## Run it on Windows

You need:

- Rust 1.85 or newer (edition 2024)
- The [pocket-tts](https://github.com/kyutai-labs/pocket-tts) Rust binary, saved as `bin/pocket-tts.exe`
- A Hugging Face token with access to the voice-cloning weights
- ffmpeg on your PATH, for reading and cleaning up recordings

```powershell
git clone https://github.com/Sunx91/voxrust-studio
cd voxrust-studio
# put pocket-tts.exe in bin/, then
$env:HF_TOKEN = "hf_..."
cargo run --release
```

Open http://localhost:8000. The engine starts on port 8001 and the terminal prints "Engine ready." when it can speak.

## Under the hood

| | |
|---|---|
| **~480 lines of Rust** | [`src/main.rs`](src/main.rs) on axum and tokio, plus unit tests. It starts the engine, serves the page, cleans up and clones voices, and proxies speech requests. Requests that need a setting the engine's server doesn't take, like temperature, run its CLI instead. There's no database and no accounts: voices are files in a folder. |
| **One HTML page** | [`src/index.html`](src/index.html) is the whole studio: console, EQ display, time-stretch, loudness meter and WAV writer included. It has no framework and no build step, and it's compiled into the binary. |
| **Small, fast model** | Kyutai Pocket TTS has about 100M parameters and runs faster than real time on two CPU cores. |
| **Careful edges** | Voice names are checked before they become file names. Voice files are served only to the engine on this PC. Streamed WAV headers are repaired before playback. Name checks and header repair have unit tests. |

```
browser ──► axum :8000 ──► pocket-tts :8001          (default reads)
   │            ├──────────► pocket-tts generate     (deliveries with a temperature)
   │            │  └─ voices/<name>.safetensors, voices/<name>-funny.safetensors …
   │            └─ ffmpeg decode + FFT denoise ──► RNNoise (nnnoiseless) ──► gate, trim, level
   └─ Web Audio: 12-band EQ + FX chain, spectrum, WSOLA speed, offline render, LUFS mastering, 24-bit WAV export
```

## Use it responsibly

Clone only your own voice. YouTube, TikTok and Meta ask you to label realistic synthetic voices, and the EU AI Act's disclosure rule has applied since August 2026. The studio has no login and listens on your local network, so run it only on a network you trust.

## Credits

Speech by [Kyutai Pocket TTS](https://github.com/kyutai-labs/pocket-tts) (MIT code, CC BY 4.0 weights). Noise removal by [nnnoiseless](https://github.com/jneem/nnnoiseless), a Rust port of RNNoise (BSD-3-Clause). Type is [Archivo](https://fonts.google.com/specimen/Archivo).
