// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace felsic::image {

// Encodes an RGB24 buffer (width * height * 3 bytes, row-major) into a valid PNG byte stream
// using zero external dependencies (uncompressed RFC 1951 stored-block zlib stream).
bool encode_rgb_png(const uint8_t* rgb,
                    uint32_t width,
                    uint32_t height,
                    std::vector<uint8_t>& out_png);

// Writes an RGB24 buffer directly to a PNG file on disk.
bool write_rgb_png(const std::string& path,
                   const uint8_t* rgb,
                   uint32_t width,
                   uint32_t height);

} // namespace felsic::image
