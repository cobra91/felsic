// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/video/h3_config.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace {

void write_le_u32(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_le_u64(std::ofstream& f, uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
void write_gguf_str(std::ofstream& f, const std::string& s) {
  write_le_u64(f, s.size());
  f.write(s.data(), static_cast<std::streamsize>(s.size()));
}
void write_tensor(std::ofstream& f, const std::string& name, uint32_t dims) {
  write_gguf_str(f, name);
  write_le_u32(f, dims);
  for (uint32_t i = 0; i < dims; ++i) write_le_u64(f, 8);
  write_le_u32(f, 0); // type F32
  write_le_u64(f, 0); // offset
}

} // namespace

int main() {
  // 1. Missing file fails gracefully.
  const auto miss = felsic::video::audit_h3_gguf("nonexistent_h3_file_12345.gguf");
  if (miss.ok || miss.error != "cannot_open_h3_gguf") {
    std::cerr << "FAIL missing file check\n";
    return 1;
  }

  // 2. Synthetic valid MiniMax-H3 video GGUF header passes audit.
  const auto tmp = std::filesystem::temp_directory_path() / "felsic_h3_synth_test.gguf";
  {
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    f.write("GGUF", 4);
    write_le_u32(f, 3); // version
    write_le_u64(f, 4); // tensor_count
    write_le_u64(f, 1); // kv_count
    write_gguf_str(f, "general.architecture");
    write_le_u32(f, 8); // string
    write_gguf_str(f, "ltx2");
    write_tensor(f, "video_patch_proj.weight", 2);
    write_tensor(f, "audio_patch_proj.weight", 2);
    write_tensor(f, "adaln_t_table", 2);
    write_tensor(f, "blocks.49.attn.q.weight", 2);
  }
  const auto ok = felsic::video::audit_h3_gguf(tmp.string());
  std::error_code ec;
  std::filesystem::remove(tmp, ec);
  if (!ok.ok || ok.architecture != "ltx2" || !ok.has_video_patch_proj ||
      !ok.has_audio_patch_proj || !ok.has_adaln_t_table || ok.block_count != 50) {
    std::cerr << "FAIL synthetic H3 GGUF audit: ok=" << ok.ok << " err=" << ok.error
              << " blocks=" << ok.block_count << "\n";
    return 1;
  }
  std::cout << "[PASS] h3_loader_test synthetic GGUF audit (arch=" << ok.architecture
            << " blocks=" << ok.block_count << ")\n";
  return 0;
}
