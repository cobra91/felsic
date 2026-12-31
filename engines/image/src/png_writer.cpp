// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/image/png_writer.hpp"

#include <algorithm>
#include <array>
#include <fstream>

namespace felsic::image {

namespace {

uint32_t crc32_update(uint32_t crc, const uint8_t* data, size_t len) noexcept {
  static const auto table = []() {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      }
      t[i] = c;
    }
    return t;
  }();
  for (size_t i = 0; i < len; ++i) {
    crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
  }
  return crc;
}

void append_be32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
  out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

void append_le16(std::vector<uint8_t>& out, uint16_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void append_chunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* data, size_t len) {
  append_be32(out, static_cast<uint32_t>(len));
  const size_t type_pos = out.size();
  out.insert(out.end(), type, type + 4);
  if (len > 0 && data != nullptr) {
    out.insert(out.end(), data, data + len);
  }
  uint32_t crc = 0xFFFFFFFFu;
  crc = crc32_update(crc, out.data() + type_pos, 4u + len);
  append_be32(out, crc ^ 0xFFFFFFFFu);
}

uint32_t adler32_compute(const uint8_t* data, size_t len) noexcept {
  uint32_t a = 1;
  uint32_t b = 0;
  constexpr uint32_t kMod = 65521u;
  for (size_t i = 0; i < len; ++i) {
    a = (a + data[i]) % kMod;
    b = (b + a) % kMod;
  }
  return (b << 16) | a;
}

} // namespace

bool encode_rgb_png(const uint8_t* rgb,
                    uint32_t width,
                    uint32_t height,
                    std::vector<uint8_t>& out_png) {
  out_png.clear();
  if (!rgb || width == 0 || height == 0) return false;
  if (width > 16384u || height > 16384u) return false;

  const size_t row_bytes = static_cast<size_t>(width) * 3u;
  const size_t raw_size = static_cast<size_t>(height) * (1u + row_bytes);
  std::vector<uint8_t> raw;
  raw.reserve(raw_size);
  for (uint32_t y = 0; y < height; ++y) {
    raw.push_back(0u); // filter type: None
    const uint8_t* row = rgb + static_cast<size_t>(y) * row_bytes;
    raw.insert(raw.end(), row, row + row_bytes);
  }

  // Wrap raw scanlines in an uncompressed RFC 1951 stored-block zlib stream
  std::vector<uint8_t> zdata;
  zdata.reserve(2u + raw.size() + (raw.size() / 65535u + 1u) * 5u + 4u);
  zdata.push_back(0x78u); // CMF: DEFLATE, 32K window
  zdata.push_back(0x01u); // FLG: no dict, check bits

  size_t offset = 0;
  while (offset < raw.size()) {
    const uint16_t chunk = static_cast<uint16_t>(std::min<size_t>(raw.size() - offset, 65535u));
    const bool is_final = (offset + chunk == raw.size());
    zdata.push_back(is_final ? 0x01u : 0x00u); // BFINAL | BTYPE=00 (stored)
    append_le16(zdata, chunk);
    append_le16(zdata, static_cast<uint16_t>(~chunk));
    zdata.insert(zdata.end(), raw.data() + offset, raw.data() + offset + chunk);
    offset += chunk;
  }
  append_be32(zdata, adler32_compute(raw.data(), raw.size()));

  static constexpr uint8_t kSig[8] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
  out_png.insert(out_png.end(), kSig, kSig + 8);

  std::vector<uint8_t> ihdr;
  ihdr.reserve(13);
  append_be32(ihdr, width);
  append_be32(ihdr, height);
  ihdr.push_back(8u); // bit depth
  ihdr.push_back(2u); // color type: RGB
  ihdr.push_back(0u); // compression
  ihdr.push_back(0u); // filter
  ihdr.push_back(0u); // interlace
  append_chunk(out_png, "IHDR", ihdr.data(), ihdr.size());
  append_chunk(out_png, "IDAT", zdata.data(), zdata.size());
  append_chunk(out_png, "IEND", nullptr, 0);
  return true;
}

bool write_rgb_png(const std::string& path,
                   const uint8_t* rgb,
                   uint32_t width,
                   uint32_t height) {
  if (path.empty()) return false;
  std::vector<uint8_t> png;
  if (!encode_rgb_png(rgb, width, height, png)) return false;
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out.is_open()) return false;
  out.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
  return out.good();
}

} // namespace felsic::image
