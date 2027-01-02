// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace felsic::omni {

struct TinyAsrConfig {
  // Optional path to libtinyasr.so / tinyasr.dll / libtinyasr.dylib.
  // When empty, auto-searched inside model_dir (or standard relative paths).
  std::string lib_path;

  // Optional directory containing libtinyasr, silero_vad.onnx, optional tinylid.bin,
  // optional tinypar.tpar, and one or more *.tzf INT4 Zipformer/Zapformer models.
  std::string model_dir;

  // Explicit .tzf model file paths (merged with any *.tzf discovered in model_dir).
  std::vector<std::string> model_paths;

  // Explicit paths (override auto-discovery inside model_dir when non-empty).
  std::string vad_path;
  std::string lid_path;
  std::string para_path;

  // Default language code ("fr", "en-US", "auto", etc.).
  std::string default_lang = "fr";

  // CPU threads per model (1..16).
  uint32_t threads = 4;

  // Beam width for full-context passes (0 = library default 4; 1 = greedy fastest).
  uint32_t beam = 1;
};

struct TinyAsrModelInfo {
  std::string path;
  uint32_t chunk_ms = 0;
  std::vector<std::string> languages;
};

struct TinyAsrTranscribeResult {
  bool ok = false;
  std::string error;
  std::string text;
  std::string language;
  float language_prob = 0.0f;
  std::string words_json = "[]";
  double audio_sec = 0.0;
  double elapsed_ms = 0.0;
  double rtf = 0.0;
};

struct TinyAsrStreamUpdate {
  bool ok = false;
  std::string error;
  std::string session_id;
  std::string language;
  std::string events_json = "[]";
  std::string committed_delta;
  std::string committed_text;
  std::string partial_text;
  bool eou_detected = false;
  float eou_prob = 0.0f;
  double eou_at_sec = 0.0;
  double elapsed_ms = 0.0;
};

// Pure C++ audio & protocol helpers (zero external dependencies; unit-testable offline).
std::vector<float> resample_linear_f32(const float* src, size_t src_count, uint32_t src_rate, uint32_t dst_rate);

bool decode_wav_to_f32_16k(const uint8_t* data,
                           size_t len,
                           std::vector<float>& out_pcm_16k,
                           uint32_t& out_orig_rate,
                           std::string& error);

bool decode_pcm_to_f32_16k(const uint8_t* data,
                           size_t len,
                           const std::string& format, // "wav" | "pcm_f32" | "pcm_s16"
                           uint32_t sample_rate,
                           std::vector<float>& out_pcm_16k,
                           std::string& error);

bool base64_decode_bytes(const std::string& b64, std::vector<uint8_t>& out, size_t max_decoded_bytes = 32u * 1024u * 1024u);

// Extracts a named part from a multipart/form-data HTTP request body.
bool extract_multipart_field(const std::string& content_type,
                             const std::string& body,
                             const std::string& field_name,
                             std::string& out_data,
                             std::string* out_filename = nullptr);

// Joins word objects from tinyasr_file_next JSON array ([{"text":"...","start":...,"end":...}]) into plain text.
std::string parse_tinyasr_words_to_text(const std::string& words_array_json);

// Parses tinyasr_session_push / finish JSON event array and updates running committed/partial state + EOU flags.
void apply_tinyasr_stream_events(const std::string& events_json,
                                 std::string& io_committed_text,
                                 std::string& out_committed_delta,
                                 std::string& out_partial_text,
                                 bool& out_eou_detected,
                                 float& out_eou_prob,
                                 double& out_eou_at_sec);

// Native C++ dynamic-ABI wrapper for TelegramMessenger/TinyASR (libtinyasr, Apache-2.0).
// Zero compile-time Rust/Python dependency; safely degrades to unloaded state if library is absent.
class TinyAsrEngine {
public:
  TinyAsrEngine();
  ~TinyAsrEngine();

  TinyAsrEngine(const TinyAsrEngine&) = delete;
  TinyAsrEngine& operator=(const TinyAsrEngine&) = delete;

  bool load(const TinyAsrConfig& cfg, std::string& error);
  void unload() noexcept;

  bool is_loaded() const noexcept { return loaded_.load(std::memory_order_acquire); }
  bool has_lid() const noexcept;
  uint32_t api_version() const noexcept;
  uint32_t chunk_ms() const noexcept;
  std::string default_lang() const;
  std::vector<std::string> supported_languages() const;
  std::vector<TinyAsrModelInfo> loaded_models() const;

  // Spoken language detection across loaded models (or custom comma-separated candidates).
  bool detect_language(const float* pcm_16k,
                       size_t num_samples,
                       const std::string& candidates,
                       std::string& out_lang,
                       float& out_prob,
                       std::string& error) const;

  // Full-context sliding-window transcription for 16 kHz mono float32 audio.
  TinyAsrTranscribeResult transcribe_pcm_f32_16k(const float* pcm_16k,
                                                 size_t num_samples,
                                                 const std::string& language = "",
                                                 uint32_t beam = 0) const;

  // One-shot WAV/PCM transcription helper.
  TinyAsrTranscribeResult transcribe_audio_bytes(const uint8_t* data,
                                                 size_t len,
                                                 const std::string& format = "wav",
                                                 uint32_t sample_rate = 16000,
                                                 const std::string& language = "",
                                                 uint32_t beam = 0) const;

  // Stateful low-latency streaming sessions (incremental partial + commit + EOU detection).
  bool create_stream_session(const std::string& language,
                             uint32_t beam,
                             bool low_cpu,
                             std::string& out_session_id,
                             std::string& out_resolved_lang,
                             std::string& error);

  TinyAsrStreamUpdate push_stream_pcm_f32_16k(const std::string& session_id,
                                              const float* pcm_16k,
                                              size_t num_samples);

  TinyAsrStreamUpdate finish_stream_session(const std::string& session_id);
  bool close_stream_session(const std::string& session_id);
  size_t active_stream_count() const;

private:
  struct Impl;
  mutable std::shared_mutex impl_mu_;
  std::unique_ptr<Impl> impl_;
  std::atomic<bool> loaded_{false};
};

} // namespace felsic::omni
