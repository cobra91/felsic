// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/omni/tinyasr_stt.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: felsic_tinyasr_cli <audio.wav> [--dir models/tinyasr] [--lib path] "
                 "[--model path.tzf] [--vad silero_vad.onnx] [--lid tinylid.bin] "
                 "[--lang fr|en-US|auto] [--threads N] [--beam N] [--stream-chunk-ms MS]\n";
    return 1;
  }

  const std::string wav_path = argv[1];
  felsic::omni::TinyAsrConfig cfg;
  cfg.model_dir = "models/tinyasr";
  cfg.default_lang = "auto";
  cfg.threads = 4;
  cfg.beam = 1;
  uint32_t stream_chunk_ms = 0;

  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--dir" && i + 1 < argc) cfg.model_dir = argv[++i];
    else if (a == "--lib" && i + 1 < argc) cfg.lib_path = argv[++i];
    else if (a == "--model" && i + 1 < argc) cfg.model_paths.emplace_back(argv[++i]);
    else if (a == "--vad" && i + 1 < argc) cfg.vad_path = argv[++i];
    else if (a == "--lid" && i + 1 < argc) cfg.lid_path = argv[++i];
    else if (a == "--lang" && i + 1 < argc) cfg.default_lang = argv[++i];
    else if (a == "--threads" && i + 1 < argc) cfg.threads = static_cast<uint32_t>(std::max(1, std::atoi(argv[++i])));
    else if (a == "--beam" && i + 1 < argc) cfg.beam = static_cast<uint32_t>(std::max(0, std::atoi(argv[++i])));
    else if (a == "--stream-chunk-ms" && i + 1 < argc) stream_chunk_ms = static_cast<uint32_t>(std::max(20, std::atoi(argv[++i])));
    else {
      std::cerr << "[FAIL] unknown argument: " << a << "\n";
      return 1;
    }
  }

  std::ifstream is(wav_path, std::ios::binary | std::ios::ate);
  if (!is.is_open()) {
    std::cerr << "[FAIL] cannot open audio file: " << wav_path << "\n";
    return 1;
  }
  const std::streamoff sz = is.tellg();
  if (sz <= 0) {
    std::cerr << "[FAIL] empty audio file\n";
    return 1;
  }
  is.seekg(0, std::ios::beg);
  std::vector<uint8_t> bytes(static_cast<size_t>(sz));
  if (!is.read(reinterpret_cast<char*>(bytes.data()), sz)) {
    std::cerr << "[FAIL] failed reading audio file\n";
    return 1;
  }

  std::vector<float> pcm;
  uint32_t orig_rate = 0;
  std::string err;
  if (!felsic::omni::decode_wav_to_f32_16k(bytes.data(), bytes.size(), pcm, orig_rate, err)) {
    std::cerr << "[FAIL] wav decode: " << err << "\n";
    return 1;
  }

  felsic::omni::TinyAsrEngine engine;
  const auto tl0 = std::chrono::steady_clock::now();
  if (!engine.load(cfg, err)) {
    std::cerr << "[FAIL] tinyasr load: " << err << "\n";
    return 1;
  }
  const auto tl1 = std::chrono::steady_clock::now();
  const double load_ms = std::chrono::duration<double, std::milli>(tl1 - tl0).count();

  std::cout << std::fixed << std::setprecision(2)
            << "[OK] TinyASR v" << engine.api_version()
            << " loaded in " << load_ms << " ms"
            << " (chunk=" << engine.chunk_ms() << " ms"
            << ", tinylid=" << (engine.has_lid() ? "yes" : "no")
            << ", langs=";
  const auto langs = engine.supported_languages();
  for (size_t i = 0; i < langs.size(); ++i) {
    if (i > 0) std::cout << ",";
    std::cout << langs[i];
  }
  std::cout << ")\n";

  // 1. One-shot full-context file transcription
  const auto res = engine.transcribe_pcm_f32_16k(pcm.data(), pcm.size(), cfg.default_lang, cfg.beam);
  if (!res.ok) {
    std::cerr << "[FAIL] transcribe: " << res.error << "\n";
    return 1;
  }
  std::cout << "[FILE] lang=" << res.language
            << " prob=" << res.language_prob
            << " audio_sec=" << res.audio_sec
            << " elapsed_ms=" << res.elapsed_ms
            << " rtf=" << std::setprecision(4) << res.rtf
            << " (" << std::setprecision(1) << (res.rtf > 0.0 ? (1.0 / res.rtf) : 0.0) << "x realtime)\n"
            << "[TEXT] " << res.text << "\n";

  // 2. Optional streaming chunk-by-chunk simulation (measures incremental push latency & EOU trigger)
  if (stream_chunk_ms > 0u) {
    std::string sid, rlang;
    if (!engine.create_stream_session(res.language, cfg.beam, false, sid, rlang, err)) {
      std::cerr << "[FAIL] stream start: " << err << "\n";
      return 1;
    }
    const size_t step = (static_cast<size_t>(stream_chunk_ms) * 16000u) / 1000u;
    double total_push_ms = 0.0;
    double max_push_ms = 0.0;
    uint32_t chunks = 0u;
    uint32_t eou_events = 0u;
    // Append 2.0 s trailing silence so the EOU head (or 1.6 s fallback) fires cleanly on short clips
    std::vector<float> padded = pcm;
    padded.resize(pcm.size() + 32000u, 0.0f);
    for (size_t off = 0; off < padded.size(); off += step) {
      const size_t n = std::min(step, padded.size() - off);
      const auto u = engine.push_stream_pcm_f32_16k(sid, padded.data() + off, n);
      if (!u.ok) {
        std::cerr << "[FAIL] stream push: " << u.error << "\n";
        return 1;
      }
      total_push_ms += u.elapsed_ms;
      max_push_ms = std::max(max_push_ms, u.elapsed_ms);
      ++chunks;
      if (u.eou_detected) {
        ++eou_events;
        std::cout << "[STREAM_EOU] at=" << std::setprecision(2) << u.eou_at_sec
                  << "s p=" << u.eou_prob
                  << " push_ms=" << u.elapsed_ms
                  << " committed=\"" << u.committed_text << "\"\n";
      }
    }
    const auto fin = engine.finish_stream_session(sid);
    if (!fin.ok) {
      std::cerr << "[FAIL] stream finish: " << fin.error << "\n";
      return 1;
    }
    std::cout << "[STREAM_DONE] chunks=" << chunks
              << " avg_push_ms=" << std::setprecision(2) << (chunks > 0 ? total_push_ms / chunks : 0.0)
              << " max_push_ms=" << max_push_ms
              << " finish_ms=" << fin.elapsed_ms
              << " eou_events=" << eou_events
              << " text=\"" << fin.committed_text << "\"\n";
  }

  return 0;
}
