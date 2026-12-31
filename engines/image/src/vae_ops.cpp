// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/image/vae_ops.hpp"

#include <algorithm>
#include <cmath>

namespace felsic::image {

void group_norm_f32(const float* x,
                    const float* gamma,
                    const float* beta,
                    float* y,
                    uint32_t channels,
                    uint32_t height,
                    uint32_t width,
                    uint32_t num_groups,
                    float eps) noexcept {
  if (!x || !y || channels == 0 || height == 0 || width == 0 || num_groups == 0) return;
  if ((channels % num_groups) != 0) return;
  const uint32_t c_per_g = channels / num_groups;
  const uint64_t hw = static_cast<uint64_t>(height) * width;
  const uint64_t group_elems = static_cast<uint64_t>(c_per_g) * hw;

  for (uint32_t g = 0; g < num_groups; ++g) {
    const uint32_t c0 = g * c_per_g;
    double sum = 0.0;
    for (uint32_t c = 0; c < c_per_g; ++c) {
      const float* row = x + static_cast<size_t>(c0 + c) * hw;
      for (uint64_t i = 0; i < hw; ++i) sum += row[i];
    }
    const double mean = sum / static_cast<double>(group_elems);
    double var_sum = 0.0;
    for (uint32_t c = 0; c < c_per_g; ++c) {
      const float* row = x + static_cast<size_t>(c0 + c) * hw;
      for (uint64_t i = 0; i < hw; ++i) {
        const double d = row[i] - mean;
        var_sum += d * d;
      }
    }
    const float inv_std = 1.0f / std::sqrt(static_cast<float>(var_sum / static_cast<double>(group_elems)) + eps);
    for (uint32_t c = 0; c < c_per_g; ++c) {
      const uint32_t ci = c0 + c;
      const float sc = gamma ? gamma[ci] : 1.0f;
      const float bs = beta ? beta[ci] : 0.0f;
      const float* src = x + static_cast<size_t>(ci) * hw;
      float* dst = y + static_cast<size_t>(ci) * hw;
      for (uint64_t i = 0; i < hw; ++i) {
        dst[i] = (src[i] - static_cast<float>(mean)) * inv_std * sc + bs;
      }
    }
  }
}

void silu_inplace_f32(float* x, uint64_t count) noexcept {
  if (!x) return;
  for (uint64_t i = 0; i < count; ++i) {
    const float v = x[i];
    x[i] = v / (1.0f + std::exp(-v));
  }
}

void conv2d_3x3_pad1_f32(const float* x,
                         const float* weight,
                         const float* bias,
                         float* y,
                         uint32_t in_c,
                         uint32_t out_c,
                         uint32_t height,
                         uint32_t width) noexcept {
  if (!x || !weight || !y || in_c == 0 || out_c == 0 || height == 0 || width == 0) return;
  const size_t hw = static_cast<size_t>(height) * width;
  for (uint32_t oc = 0; oc < out_c; ++oc) {
    const float b = bias ? bias[oc] : 0.0f;
    float* out_plane = y + static_cast<size_t>(oc) * hw;
    for (uint32_t oh = 0; oh < height; ++oh) {
      for (uint32_t ow = 0; ow < width; ++ow) {
        float acc = b;
        for (uint32_t ic = 0; ic < in_c; ++ic) {
          const float* in_plane = x + static_cast<size_t>(ic) * hw;
          const float* k_plane = weight + (static_cast<size_t>(oc) * in_c + ic) * 9u;
          for (int kh = -1; kh <= 1; ++kh) {
            const int ih = static_cast<int>(oh) + kh;
            if (ih < 0 || ih >= static_cast<int>(height)) continue;
            for (int kw = -1; kw <= 1; ++kw) {
              const int iw = static_cast<int>(ow) + kw;
              if (iw < 0 || iw >= static_cast<int>(width)) continue;
              acc += in_plane[static_cast<size_t>(ih) * width + iw] * k_plane[(kh + 1) * 3 + (kw + 1)];
            }
          }
        }
        out_plane[static_cast<size_t>(oh) * width + ow] = acc;
      }
    }
  }
}

void upsample_nearest_2x_f32(const float* x,
                             float* y,
                             uint32_t channels,
                             uint32_t height,
                             uint32_t width) noexcept {
  if (!x || !y || channels == 0 || height == 0 || width == 0) return;
  const uint32_t out_h = height * 2u;
  const uint32_t out_w = width * 2u;
  for (uint32_t c = 0; c < channels; ++c) {
    const float* src = x + static_cast<size_t>(c) * height * width;
    float* dst = y + static_cast<size_t>(c) * out_h * out_w;
    for (uint32_t h = 0; h < height; ++h) {
      for (uint32_t w = 0; w < width; ++w) {
        const float v = src[static_cast<size_t>(h) * width + w];
        const size_t dh = static_cast<size_t>(h) * 2u;
        const size_t dw = static_cast<size_t>(w) * 2u;
        dst[dh * out_w + dw] = v;
        dst[dh * out_w + dw + 1u] = v;
        dst[(dh + 1u) * out_w + dw] = v;
        dst[(dh + 1u) * out_w + dw + 1u] = v;
      }
    }
  }
}

void chw_f32_to_rgb24(const float* chw,
                      uint8_t* rgb,
                      uint32_t height,
                      uint32_t width) noexcept {
  if (!chw || !rgb || height == 0 || width == 0) return;
  const size_t hw = static_cast<size_t>(height) * width;
  for (size_t i = 0; i < hw; ++i) {
    for (size_t c = 0; c < 3; ++c) {
      const float clamped = std::max(-1.0f, std::min(1.0f, chw[c * hw + i]));
      const float scaled = (clamped * 0.5f + 0.5f) * 255.0f;
      rgb[i * 3u + c] = static_cast<uint8_t>(std::lround(scaled));
    }
  }
}

int vae_resnet_block_f32(const float* x,
                         uint32_t in_c,
                         uint32_t out_c,
                         uint32_t height,
                         uint32_t width,
                         uint32_t num_groups,
                         const float* norm1_g, const float* norm1_b,
                         const float* conv1_w, const float* conv1_b,
                         const float* norm2_g, const float* norm2_b,
                         const float* conv2_w, const float* conv2_b,
                         const float* shortcut_w, const float* shortcut_b,
                         float* tmp1,
                         float* tmp2,
                         float* y,
                         float eps) noexcept {
  if (!x || !conv1_w || !conv2_w || !tmp1 || !tmp2 || !y) return -1;
  if (in_c == 0 || out_c == 0 || height == 0 || width == 0 || num_groups == 0) return -1;
  if (in_c != out_c && !shortcut_w) return -1;

  const size_t hw = static_cast<size_t>(height) * width;
  const size_t in_n = static_cast<size_t>(in_c) * hw;
  const size_t out_n = static_cast<size_t>(out_c) * hw;

  // norm1 -> silu -> conv1
  group_norm_f32(x, norm1_g, norm1_b, tmp1, in_c, height, width, num_groups, eps);
  silu_inplace_f32(tmp1, in_n);
  conv2d_3x3_pad1_f32(tmp1, conv1_w, conv1_b, tmp2, in_c, out_c, height, width);

  // norm2 -> silu -> conv2
  group_norm_f32(tmp2, norm2_g, norm2_b, tmp1, out_c, height, width, num_groups, eps);
  silu_inplace_f32(tmp1, out_n);
  conv2d_3x3_pad1_f32(tmp1, conv2_w, conv2_b, tmp2, out_c, out_c, height, width);

  // residual skip
  if (in_c == out_c) {
    for (size_t i = 0; i < out_n; ++i) {
      y[i] = x[i] + tmp2[i];
    }
  } else {
    for (uint32_t oc = 0; oc < out_c; ++oc) {
      const float b = shortcut_b ? shortcut_b[oc] : 0.0f;
      for (size_t p = 0; p < hw; ++p) {
        float acc = b;
        for (uint32_t ic = 0; ic < in_c; ++ic) {
          acc += x[static_cast<size_t>(ic) * hw + p] * shortcut_w[static_cast<size_t>(oc) * in_c + ic];
        }
        y[static_cast<size_t>(oc) * hw + p] = acc + tmp2[static_cast<size_t>(oc) * hw + p];
      }
    }
  }
  return 0;
}

int vae_attention_block_f32(const float* x,
                            uint32_t channels,
                            uint32_t height,
                            uint32_t width,
                            uint32_t num_groups,
                            const float* norm_g, const float* norm_b,
                            const float* q_w, const float* q_b,
                            const float* k_w, const float* k_b,
                            const float* v_w, const float* v_b,
                            const float* proj_w, const float* proj_b,
                            float* ws_norm,
                            float* ws_q,
                            float* ws_k,
                            float* ws_v,
                            float* y,
                            float eps) noexcept {
  if (!x || !q_w || !k_w || !v_w || !proj_w || !ws_norm || !ws_q || !ws_k || !ws_v || !y) return -1;
  if (channels == 0 || height == 0 || width == 0 || num_groups == 0) return -1;

  const size_t hw = static_cast<size_t>(height) * width;
  const size_t total = static_cast<size_t>(channels) * hw;

  group_norm_f32(x, norm_g, norm_b, ws_norm, channels, height, width, num_groups, eps);

  auto conv1x1 = [&](const float* in_buf, const float* w, const float* b, float* out_buf) {
    for (uint32_t oc = 0; oc < channels; ++oc) {
      const float bias = b ? b[oc] : 0.0f;
      for (size_t p = 0; p < hw; ++p) {
        float acc = bias;
        for (uint32_t ic = 0; ic < channels; ++ic) {
          acc += in_buf[static_cast<size_t>(ic) * hw + p] * w[static_cast<size_t>(oc) * channels + ic];
        }
        out_buf[static_cast<size_t>(oc) * hw + p] = acc;
      }
    }
  };

  conv1x1(ws_norm, q_w, q_b, ws_q);
  conv1x1(ws_norm, k_w, k_b, ws_k);
  conv1x1(ws_norm, v_w, v_b, ws_v);

  const float scale = 1.0f / std::sqrt(static_cast<float>(channels));
  for (size_t i = 0; i < hw; ++i) {
    float max_score = -1e30f;
    for (size_t j = 0; j < hw; ++j) {
      float dot = 0.0f;
      for (uint32_t c = 0; c < channels; ++c) {
        dot += ws_q[static_cast<size_t>(c) * hw + i] * ws_k[static_cast<size_t>(c) * hw + j];
      }
      const float s = dot * scale;
      if (s > max_score) max_score = s;
    }
    float sum_exp = 0.0f;
    for (uint32_t c = 0; c < channels; ++c) {
      ws_norm[static_cast<size_t>(c) * hw + i] = 0.0f;
    }
    for (size_t j = 0; j < hw; ++j) {
      float dot = 0.0f;
      for (uint32_t c = 0; c < channels; ++c) {
        dot += ws_q[static_cast<size_t>(c) * hw + i] * ws_k[static_cast<size_t>(c) * hw + j];
      }
      const float e = std::exp(dot * scale - max_score);
      sum_exp += e;
      for (uint32_t c = 0; c < channels; ++c) {
        ws_norm[static_cast<size_t>(c) * hw + i] += e * ws_v[static_cast<size_t>(c) * hw + j];
      }
    }
    const float inv = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (uint32_t c = 0; c < channels; ++c) {
      ws_norm[static_cast<size_t>(c) * hw + i] *= inv;
    }
  }

  conv1x1(ws_norm, proj_w, proj_b, ws_q);
  for (size_t i = 0; i < total; ++i) {
    y[i] = x[i] + ws_q[i];
  }
  return 0;
}

} // namespace felsic::image
