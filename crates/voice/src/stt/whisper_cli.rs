//! whisper-cli (whisper.cpp) STT provider implementation.
//!
//! whisper.cpp is a port of OpenAI's Whisper model to C/C++, offering
//! fast local inference on CPU or GPU. This provider wraps the CLI tool.
//!
//! Installation:
//! - macOS: `brew install whisper-cpp`
//! - From source: https://github.com/ggerganov/whisper.cpp
//!
//! Models can be downloaded from:
//! https://huggingface.co/ggerganov/whisper.cpp

use {
    anyhow::{Context, Result, anyhow},
    async_trait::async_trait,
    serde::Deserialize,
    std::process::Stdio,
    tokio::process::Command,
};

use super::{SttProvider, TranscribeRequest, Transcript, Word, cli_utils};

/// Binary name for whisper.cpp CLI.
const BINARY_NAME: &str = "whisper-cli";

/// Alternative binary name (some installations use this).
const ALT_BINARY_NAME: &str = "whisper";

/// whisper-cli (whisper.cpp) STT provider.
#[derive(Clone, Debug)]
pub struct WhisperCliStt {
    binary_path: Option<String>,
    model_path: Option<String>,
    language: Option<String>,
}

impl Default for WhisperCliStt {
    fn default() -> Self {
        Self::new()
    }
}

impl WhisperCliStt {
    /// Create a new whisper-cli STT provider.
    #[must_use]
    pub fn new() -> Self {
        Self {
            binary_path: None,
            model_path: None,
            language: None,
        }
    }

    /// Create with custom options.
    #[must_use]
    pub fn with_options(
        binary_path: Option<String>,
        model_path: Option<String>,
        language: Option<String>,
    ) -> Self {
        Self {
            binary_path,
            model_path,
            language,
        }
    }

    /// Find the whisper-cli binary.
    fn find_binary(&self) -> Option<std::path::PathBuf> {
        cli_utils::find_binary(BINARY_NAME, self.binary_path.as_deref())
            .or_else(|| cli_utils::find_binary(ALT_BINARY_NAME, None))
    }

    /// Get the model path, returning an error if not configured.
    fn get_model_path(&self) -> Result<std::path::PathBuf> {
        self.model_path
            .as_ref()
            .map(|p| cli_utils::expand_tilde(p))
            .filter(|p| p.exists())
            .ok_or_else(|| anyhow!("whisper-cli model path not configured or file not found"))
    }
}

#[async_trait]
impl SttProvider for WhisperCliStt {
    fn id(&self) -> &'static str {
        "whisper-cli"
    }

    fn name(&self) -> &'static str {
        "whisper.cpp"
    }

    fn is_configured(&self) -> bool {
        // Need both binary and model to be configured
        self.find_binary().is_some()
            && self
                .model_path
                .as_ref()
                .is_some_and(|p| cli_utils::expand_tilde(p).exists())
    }

    async fn transcribe(&self, request: TranscribeRequest) -> Result<Transcript> {
        let binary = self
            .find_binary()
            .ok_or_else(|| anyhow!("whisper-cli binary not found in PATH"))?;

        let model_path = self.get_model_path()?;

        // Write audio to temp file (whisper-cli needs a file path)
        let (_temp_file, audio_path) = cli_utils::write_temp_audio(&request.audio, request.format)?;

        // whisper-cli -oj only creates JSON output for WAV files; convert if needed
        let wav_path = audio_path.with_extension("wav");
        let audio_path = if audio_path.extension().and_then(|e| e.to_str()) != Some("wav") {
            Command::new("ffmpeg")
                .args(["-y", "-i"])
                .arg(&audio_path)
                .arg(&wav_path)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await
                .context("failed to run ffmpeg for WAV conversion")?;
            wav_path.clone()
        } else {
            audio_path
        };

        // Build command
        let mut cmd = Command::new(&binary);
        cmd.arg("-m").arg(&model_path);
        cmd.arg("-f").arg(&audio_path);
        cmd.arg("-oj"); // Output JSON
        cmd.arg("--no-prints"); // Suppress progress output

        // Language: use configured/requested language, or "auto" for auto-detection
        // (whisper-cli defaults to "en" if no -l flag is passed)
        let lang = request
            .language
            .as_deref()
            .or(self.language.as_deref())
            .unwrap_or("auto");
        cmd.arg("-l").arg(lang);

        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());

        let output = cmd
            .output()
            .await
            .context("failed to execute whisper-cli")?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(anyhow!("whisper-cli failed: {}", stderr));
        }

        // whisper-cli writes JSON to <audio_path>.json (appends, not replaces extension)
        // e.g. /tmp/audio.ogg -> /tmp/audio.ogg.json
        let json_path = {
            let mut s = audio_path.as_os_str().to_owned();
            s.push(".json");
            std::path::PathBuf::from(s)
        };
        let json_str = tokio::fs::read_to_string(&json_path)
            .await
            .context("failed to read whisper-cli JSON output file")?;
        let _ = tokio::fs::remove_file(&json_path).await;

        // whisper-cli outputs JSON with transcription data
        let response: WhisperCliResponse =
            serde_json::from_str(&json_str).context("failed to parse whisper-cli JSON output")?;

        // Combine all segment texts
        let text = response
            .transcription
            .iter()
            .map(|seg| seg.text.trim())
            .collect::<Vec<_>>()
            .join(" ");

        // whisper-cli -oj provides segment-level offsets but not word-level timestamps
        let words: Option<Vec<Word>> = None;

        Ok(Transcript {
            text,
            language: response.result.language.clone(),
            confidence: None, // whisper-cli doesn't provide confidence
            duration_seconds: None,
            words,
        })
    }
}

// ── CLI Output Types ──────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
struct WhisperCliResponse {
    #[serde(default)]
    result: WhisperCliResult,
    #[serde(default)]
    transcription: Vec<WhisperCliSegment>,
}

#[derive(Debug, Default, Deserialize)]
struct WhisperCliResult {
    #[serde(default)]
    language: Option<String>,
}

// Actual whisper-cli -oj JSON format:
// {
//   "timestamps": {"from": "00:00:00,000", "to": "00:00:01,000"},
//   "offsets": {"from": 0, "to": 1000},
//   "text": " Hello"
// }
#[derive(Debug, Deserialize)]
struct WhisperCliSegment {
    #[serde(default)]
    text: String,
    offsets: Option<WhisperCliOffsets>,
}

#[derive(Debug, Deserialize)]
struct WhisperCliOffsets {
    from: u64,
    to: u64,
}

#[allow(clippy::unwrap_used, clippy::expect_used)]
#[cfg(test)]
mod tests {
    use {super::*, crate::tts::AudioFormat, bytes::Bytes};

    #[test]
    fn test_provider_metadata() {
        let provider = WhisperCliStt::new();
        assert_eq!(provider.id(), "whisper-cli");
        assert_eq!(provider.name(), "whisper.cpp");
        // Not configured without model path
        assert!(!provider.is_configured());
    }

    #[test]
    fn test_with_options() {
        let provider = WhisperCliStt::with_options(
            Some("/usr/local/bin/whisper-cli".into()),
            Some("~/.moltis/models/ggml-base.en.bin".into()),
            Some("en".into()),
        );
        assert_eq!(
            provider.binary_path,
            Some("/usr/local/bin/whisper-cli".into())
        );
        assert_eq!(
            provider.model_path,
            Some("~/.moltis/models/ggml-base.en.bin".into())
        );
        assert_eq!(provider.language, Some("en".into()));
    }

    #[test]
    fn test_whisper_cli_response_parsing() {
        // Matches actual whisper-cli -oj output format
        let json = r#"{
            "result": {
                "language": "en"
            },
            "transcription": [
                {
                    "timestamps": {"from": "00:00:00,000", "to": "00:00:02,000"},
                    "offsets": {"from": 0, "to": 2000},
                    "text": " Hello, how are you?"
                }
            ]
        }"#;

        let response: WhisperCliResponse = serde_json::from_str(json).unwrap();
        assert_eq!(response.result.language, Some("en".into()));
        assert_eq!(response.transcription.len(), 1);
        assert_eq!(response.transcription[0].text, " Hello, how are you?");
        assert_eq!(response.transcription[0].offsets.as_ref().unwrap().from, 0);
        assert_eq!(response.transcription[0].offsets.as_ref().unwrap().to, 2000);
    }

    #[test]
    fn test_whisper_cli_response_minimal() {
        let json = r#"{
            "result": {},
            "transcription": [
                {"text": "Hello"}
            ]
        }"#;
        let response: WhisperCliResponse = serde_json::from_str(json).unwrap();
        assert!(response.result.language.is_none());
        assert_eq!(response.transcription[0].text, "Hello");
        assert!(response.transcription[0].offsets.is_none());
    }

    #[tokio::test]
    async fn test_transcribe_without_config() {
        let provider = WhisperCliStt::new();
        let request = TranscribeRequest {
            audio: Bytes::from_static(b"fake audio"),
            format: AudioFormat::Mp3,
            language: None,
            prompt: None,
        };

        let result = provider.transcribe(request).await;
        assert!(result.is_err());
        // Either binary not found or model not configured
        let err = result.unwrap_err().to_string();
        assert!(err.contains("not found") || err.contains("not configured"));
    }
}
