// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/omni/minicpm_tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <limits>
#include <queue>

namespace felsic::omni {

namespace {

std::string codepoint_to_utf8(uint32_t cp) {
  std::string s;
  if (cp < 0x80u) {
    s.push_back(static_cast<char>(cp));
  } else if (cp < 0x800u) {
    s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
  return s;
}

bool is_gpt2_direct_byte(int b) noexcept {
  return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
}

const std::array<std::string, 256>& byte_to_gpt2_utf8() {
  static const std::array<std::string, 256> tbl = [] {
    std::array<std::string, 256> t;
    uint32_t next = 256;
    for (int b = 0; b < 256; ++b) {
      const uint32_t cp = is_gpt2_direct_byte(b) ? static_cast<uint32_t>(b) : next++;
      t[static_cast<size_t>(b)] = codepoint_to_utf8(cp);
    }
    return t;
  }();
  return tbl;
}

const std::unordered_map<uint32_t, uint8_t>& gpt2_cp_to_byte() {
  static const std::unordered_map<uint32_t, uint8_t> mp = [] {
    std::unordered_map<uint32_t, uint8_t> m;
    uint32_t next = 256;
    for (int b = 0; b < 256; ++b) {
      const uint32_t cp = is_gpt2_direct_byte(b) ? static_cast<uint32_t>(b) : next++;
      m[cp] = static_cast<uint8_t>(b);
    }
    return m;
  }();
  return mp;
}

std::string bytes_from_gpt2_utf8(const std::string& enc) {
  const auto& mp = gpt2_cp_to_byte();
  std::string out;
  out.reserve(enc.size());
  size_t i = 0;
  while (i < enc.size()) {
    const unsigned char c = static_cast<unsigned char>(enc[i]);
    uint32_t cp = c;
    size_t len = 1;
    if ((c & 0xE0u) == 0xC0u && i + 1 < enc.size()) {
      cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(enc[i + 1]) & 0x3Fu);
      len = 2;
    } else if ((c & 0xF0u) == 0xE0u && i + 2 < enc.size()) {
      cp = ((c & 0x0Fu) << 12) |
           ((static_cast<unsigned char>(enc[i + 1]) & 0x3Fu) << 6) |
           (static_cast<unsigned char>(enc[i + 2]) & 0x3Fu);
      len = 3;
    } else if ((c & 0xF8u) == 0xF0u && i + 3 < enc.size()) {
      cp = ((c & 0x07u) << 18) |
           ((static_cast<unsigned char>(enc[i + 1]) & 0x3Fu) << 12) |
           ((static_cast<unsigned char>(enc[i + 2]) & 0x3Fu) << 6) |
           (static_cast<unsigned char>(enc[i + 3]) & 0x3Fu);
      len = 4;
    }
    const auto it = mp.find(cp);
    if (it != mp.end()) out.push_back(static_cast<char>(it->second));
    else out.append(enc, i, len);
    i += len;
  }
  return out;
}

struct Utf8Cp {
  uint32_t cp = 0;
  size_t start = 0;
  size_t len = 1;
};

std::vector<Utf8Cp> decode_utf8_cps(const std::string& s) {
  std::vector<Utf8Cp> cps;
  cps.reserve(s.size());
  size_t i = 0;
  while (i < s.size()) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    uint32_t cp = c;
    size_t len = 1;
    if ((c & 0x80u) == 0u) {
      cp = c;
      len = 1;
    } else if ((c & 0xE0u) == 0xC0u && i + 1 < s.size()) {
      cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
      len = 2;
    } else if ((c & 0xF0u) == 0xE0u && i + 2 < s.size()) {
      cp = ((c & 0x0Fu) << 12) |
           ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
           (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
      len = 3;
    } else if ((c & 0xF8u) == 0xF0u && i + 3 < s.size()) {
      cp = ((c & 0x07u) << 18) |
           ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
           ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
           (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
      len = 4;
    }
    cps.push_back({cp, i, len});
    i += len;
  }
  return cps;
}

bool is_unicode_ws(uint32_t cp) noexcept {
  return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
         cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u ||
         (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x2028u || cp == 0x2029u ||
         cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u;
}

bool is_unicode_number(uint32_t cp) noexcept {
  if (cp >= '0' && cp <= '9') return true;
  if (cp == 0x00B2u || cp == 0x00B3u || cp == 0x00B9u || (cp >= 0x00BCu && cp <= 0x00BEu)) return true;
  if (cp >= 0x0660u && cp <= 0x0669u) return true;
  if (cp >= 0x06F0u && cp <= 0x06F9u) return true;
  if (cp >= 0x0966u && cp <= 0x096Fu) return true;
  if (cp >= 0xFF10u && cp <= 0xFF19u) return true;
  return false;
}

bool is_unicode_letter(uint32_t cp) noexcept {
  if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
  if (cp < 0x80u) return false;
  // Latin-1 Supplement letters (excludes punctuation/symbols like 0xD7, 0xF7)
  if (cp == 0x00AAu || cp == 0x00B5u || cp == 0x00BAu) return true;
  if ((cp >= 0x00C0u && cp <= 0x00D6u) || (cp >= 0x00D8u && cp <= 0x00F6u) || (cp >= 0x00F8u && cp <= 0x02AFu)) return true;
  if (cp >= 0x0370u && cp <= 0x052Fu && cp != 0x037Eu && cp != 0x0387u) return true; // Greek & Cyrillic
  if (cp >= 0x0531u && cp <= 0x0587u) return true; // Armenian
  if (cp >= 0x05D0u && cp <= 0x05EAu) return true; // Hebrew
  if (cp >= 0x0620u && cp <= 0x064Au) return true; // Arabic
  if (cp >= 0x066Eu && cp <= 0x06D5u) return true; // Arabic ext
  if (cp >= 0x0904u && cp <= 0x0939u) return true; // Devanagari
  if (cp >= 0x1E00u && cp <= 0x1EFFu) return true; // Latin Extended Additional
  if (cp >= 0x3041u && cp <= 0x3096u) return true; // Hiragana
  if (cp >= 0x30A1u && cp <= 0x30FAu) return true; // Katakana
  if (cp >= 0x3400u && cp <= 0x4DBFu) return true; // CJK Ext A
  if (cp >= 0x4E00u && cp <= 0x9FFFu) return true; // CJK Unified Ideographs
  if (cp >= 0xAC00u && cp <= 0xD7AFu) return true; // Hangul Syllables
  if (cp >= 0xF900u && cp <= 0xFAFFu) return true; // CJK Compatibility Ideographs
  if (cp >= 0xFF21u && cp <= 0xFF3Au) return true; // Fullwidth A-Z
  if (cp >= 0xFF41u && cp <= 0xFF5Au) return true; // Fullwidth a-z
  return false;
}

bool is_rn(uint32_t cp) noexcept {
  return cp == '\r' || cp == '\n';
}

char ascii_lower(uint32_t cp) noexcept {
  return (cp >= 'A' && cp <= 'Z') ? static_cast<char>(cp - 'A' + 'a') : static_cast<char>(cp & 0x7Fu);
}

// Exact Qwen2 / Qwen3.5 (`qwen35`) pre-tokenizer regex:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::string> pretokenize_qwen35(const std::string& text) {
  const auto cps = decode_utf8_cps(text);
  const size_t n = cps.size();
  std::vector<std::string> out;
  size_t i = 0;

  auto emit = [&](size_t a, size_t b) {
    if (b <= a) return;
    const size_t byte_a = cps[a].start;
    const size_t byte_b = cps[b - 1].start + cps[b - 1].len;
    out.push_back(text.substr(byte_a, byte_b - byte_a));
  };

  while (i < n) {
    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (cps[i].cp == '\'' && i + 1 < n) {
      const char c1 = ascii_lower(cps[i + 1].cp);
      if (cps[i + 1].cp < 128u) {
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
          emit(i, i + 2);
          i += 2;
          continue;
        }
        if (i + 2 < n && cps[i + 2].cp < 128u) {
          const char c2 = ascii_lower(cps[i + 2].cp);
          if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            emit(i, i + 3);
            i += 3;
            continue;
          }
        }
      }
    }

    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
    if (is_unicode_letter(cps[i].cp)) {
      size_t j = i + 1;
      while (j < n && is_unicode_letter(cps[j].cp)) ++j;
      emit(i, j);
      i = j;
      continue;
    }
    if (!is_rn(cps[i].cp) && !is_unicode_number(cps[i].cp) && i + 1 < n && is_unicode_letter(cps[i + 1].cp)) {
      size_t j = i + 2;
      while (j < n && is_unicode_letter(cps[j].cp)) ++j;
      emit(i, j);
      i = j;
      continue;
    }

    // 3. \p{N} (single digit)
    if (is_unicode_number(cps[i].cp)) {
      emit(i, i + 1);
      ++i;
      continue;
    }

    // 4. " ?[^\s\p{L}\p{N}]+[\r\n]*"
    {
      size_t start = i;
      size_t k = i;
      if (cps[k].cp == ' ' && k + 1 < n) ++k;
      if (k < n && !is_unicode_ws(cps[k].cp) && !is_unicode_letter(cps[k].cp) && !is_unicode_number(cps[k].cp)) {
        size_t j = k + 1;
        while (j < n && !is_unicode_ws(cps[j].cp) && !is_unicode_letter(cps[j].cp) && !is_unicode_number(cps[j].cp)) {
          ++j;
        }
        while (j < n && is_rn(cps[j].cp)) ++j;
        emit(start, j);
        i = j;
        continue;
      }
    }

    // 5. \s*[\r\n]+  or  \s+(?!\S)  or  \s+
    if (is_unicode_ws(cps[i].cp)) {
      size_t j = i;
      size_t last_rn = std::string::npos;
      while (j < n && is_unicode_ws(cps[j].cp)) {
        if (is_rn(cps[j].cp)) last_rn = j;
        ++j;
      }
      if (last_rn != std::string::npos) {
        // \s*[\r\n]+ matches up through the last \r/\n in this whitespace run
        emit(i, last_rn + 1);
        i = last_rn + 1;
        continue;
      }
      // Pure non-newline whitespace run [i, j):
      // \s+(?!\S) matches [i, j-1) when j < n (followed by non-whitespace) and j - i > 1,
      // leaving the final space to attach to the next token!
      if (j < n && j - i > 1) {
        emit(i, j - 1);
        i = j - 1;
      } else {
        emit(i, j);
        i = j;
      }
      continue;
    }

    // Safety fallback (single codepoint)
    emit(i, i + 1);
    ++i;
  }
  return out;
}

std::string trim_ws(const std::string& s) {
  size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

} // namespace

bool MiniCpmTokenizer::init(const std::vector<std::string>& tokens,
                            const std::vector<std::string>& merges,
                            const std::vector<int32_t>& token_types,
                            uint32_t bos_id,
                            uint32_t eos_id,
                            uint32_t pad_id,
                            const std::string& chat_template,
                            std::string& error) {
  if (tokens.empty()) {
    error = "empty_vocab_tokens";
    return false;
  }
  id_to_token_ = tokens;
  token_types_ = token_types;
  bos_id_ = bos_id;
  eos_id_ = eos_id;
  pad_id_ = pad_id;
  chat_template_ = chat_template;

  token_to_id_.clear();
  token_to_id_.reserve(tokens.size() * 2);
  special_tokens_.clear();

  for (size_t i = 0; i < tokens.size(); ++i) {
    token_to_id_[tokens[i]] = static_cast<int32_t>(i);
    const int32_t tt = (i < token_types.size()) ? token_types[i] : 1;
    // GGUF token_type: 3 = CONTROL, 4 = USER_DEFINED
    if ((tt == 3 || tt == 4) && !tokens[i].empty()) {
      special_tokens_.emplace_back(tokens[i], static_cast<int32_t>(i));
    }
  }
  std::sort(special_tokens_.begin(), special_tokens_.end(),
            [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

  merge_ranks_.clear();
  merge_ranks_.reserve(merges.size() * 2);
  for (size_t r = 0; r < merges.size(); ++r) {
    merge_ranks_[merges[r]] = static_cast<int32_t>(r);
  }

  const auto it_im_end = token_to_id_.find("<|im_end|>");
  im_end_id_ = (it_im_end != token_to_id_.end()) ? it_im_end->second : -1;
  const auto it_eot = token_to_id_.find("<|endoftext|>");
  endoftext_id_ = (it_eot != token_to_id_.end()) ? it_eot->second : -1;
  return true;
}

void MiniCpmTokenizer::encode_segment_bpe(const std::string& raw, std::vector<int32_t>& out) const {
  if (raw.empty()) return;
  const auto& tbl = byte_to_gpt2_utf8();

  // Direct fast-path if entire byte-encoded word is already a single vocab token?
  // Note: BPE merges are order-dependent, so run standard lowest-rank merge loop.
  struct Sym {
    std::string text;
    int prev = -1;
    int next = -1;
    bool alive = true;
  };
  std::vector<Sym> syms;
  syms.reserve(raw.size());
  for (size_t i = 0; i < raw.size(); ++i) {
    Sym s;
    s.text = tbl[static_cast<unsigned char>(raw[i])];
    s.prev = static_cast<int>(i) - 1;
    s.next = (i + 1 < raw.size()) ? static_cast<int>(i + 1) : -1;
    syms.push_back(std::move(s));
  }

  struct Cand {
    int32_t rank;
    int left;
    int right;
    size_t left_len;
    size_t right_len;
    bool operator>(const Cand& o) const noexcept {
      if (rank != o.rank) return rank > o.rank;
      return left > o.left;
    }
  };
  std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;

  auto try_push = [&](int l, int r) {
    if (l < 0 || r < 0) return;
    std::string key;
    key.reserve(syms[l].text.size() + 1 + syms[r].text.size());
    key += syms[l].text;
    key.push_back(' ');
    key += syms[r].text;
    const auto it = merge_ranks_.find(key);
    if (it != merge_ranks_.end()) {
      pq.push({it->second, l, r, syms[l].text.size(), syms[r].text.size()});
    }
  };

  for (int i = 0; i + 1 < static_cast<int>(syms.size()); ++i) {
    try_push(i, i + 1);
  }

  while (!pq.empty()) {
    const Cand c = pq.top();
    pq.pop();
    if (!syms[c.left].alive || !syms[c.right].alive) continue;
    if (syms[c.left].next != c.right) continue;
    if (syms[c.left].text.size() != c.left_len || syms[c.right].text.size() != c.right_len) continue;

    syms[c.left].text += syms[c.right].text;
    syms[c.right].alive = false;
    const int nr = syms[c.right].next;
    syms[c.left].next = nr;
    if (nr >= 0) syms[nr].prev = c.left;

    try_push(syms[c.left].prev, c.left);
    try_push(c.left, nr);
  }

  for (int idx = 0; idx >= 0; idx = syms[idx].next) {
    if (!syms[idx].alive) continue;
    const auto it = token_to_id_.find(syms[idx].text);
    if (it != token_to_id_.end()) {
      out.push_back(it->second);
    }
  }
}

void MiniCpmTokenizer::encode_plain_text(const std::string& text, std::vector<int32_t>& out) const {
  const auto chunks = pretokenize_qwen35(text);
  for (const auto& ch : chunks) {
    encode_segment_bpe(ch, out);
  }
}

std::vector<int32_t> MiniCpmTokenizer::encode(const std::string& text, bool allow_special) const {
  std::vector<int32_t> out;
  if (!allow_special) {
    encode_plain_text(text, out);
    return out;
  }
  size_t pos = 0;
  while (pos < text.size()) {
    int32_t match_id = -1;
    size_t match_len = 0;
    for (const auto& st : special_tokens_) {
      if (text.compare(pos, st.first.size(), st.first) == 0) {
        match_id = st.second;
        match_len = st.first.size();
        break;
      }
    }
    if (match_id >= 0) {
      out.push_back(match_id);
      pos += match_len;
      continue;
    }
    size_t next_special = text.size();
    for (const auto& st : special_tokens_) {
      const size_t found = text.find(st.first, pos);
      if (found != std::string::npos && found < next_special) {
        next_special = found;
      }
    }
    encode_plain_text(text.substr(pos, next_special - pos), out);
    pos = next_special;
  }
  return out;
}

std::vector<int32_t> MiniCpmTokenizer::encode_chat(const std::vector<ChatMessage>& messages,
                                                   bool add_generation_prompt,
                                                   bool enable_thinking) const {
  std::vector<int32_t> out;
  auto append_special = [&](const std::string& s) {
    const auto ids = encode(s, true);
    out.insert(out.end(), ids.begin(), ids.end());
  };
  auto append_plain = [&](const std::string& s) {
    encode_plain_text(s, out);
  };

  for (size_t i = 0; i < messages.size(); ++i) {
    const auto& m = messages[i];
    const std::string content = trim_ws(m.content);
    if (m.role == "system") {
      if (i == 0) {
        append_special("<|im_start|>system\n");
        append_plain(content);
        append_special("<|im_end|>\n");
      }
    } else if (m.role == "user") {
      append_special("<|im_start|>user\n");
      append_plain(content);
      append_special("<|im_end|>\n");
    } else if (m.role == "assistant") {
      std::string body = content;
      const size_t end_think = body.rfind("</think>");
      if (end_think != std::string::npos) {
        body = body.substr(end_think + 8);
        size_t s = 0;
        while (s < body.size() && body[s] == '\n') ++s;
        body = body.substr(s);
      }
      append_special("<|im_start|>assistant\n<think>\n\n</think>\n\n");
      append_plain(body);
      append_special("<|im_end|>\n");
    } else if (m.role == "tool") {
      append_special("<|im_start|>user\n<tool_response>\n");
      append_plain(content);
      append_special("\n</tool_response><|im_end|>\n");
    }
  }
  if (add_generation_prompt) {
    if (enable_thinking) {
      append_special("<|im_start|>assistant\n<think>\n");
    } else {
      append_special("<|im_start|>assistant\n<think>\n\n</think>\n\n");
    }
  }
  return out;
}

std::string MiniCpmTokenizer::decode_token(int32_t id, bool skip_control) const {
  if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return {};
  const size_t u = static_cast<size_t>(id);
  const int32_t tt = (u < token_types_.size()) ? token_types_[u] : 1;
  if (tt == 3) {
    if (!skip_control || id_to_token_[u] == "<think>" || id_to_token_[u] == "</think>") {
      return id_to_token_[u];
    }
    return {};
  }
  if (tt == 4) {
    return id_to_token_[u];
  }
  return bytes_from_gpt2_utf8(id_to_token_[u]);
}

std::string MiniCpmTokenizer::decode(const std::vector<int32_t>& ids, bool skip_control) const {
  std::string out;
  for (int32_t id : ids) out += decode_token(id, skip_control);
  return out;
}

std::string MiniCpmTokenizer::format_chat_prompt(const std::vector<ChatMessage>& messages,
                                                 bool add_generation_prompt,
                                                 bool enable_thinking) {
  std::string out;
  for (size_t i = 0; i < messages.size(); ++i) {
    const auto& m = messages[i];
    const std::string content = trim_ws(m.content);
    if (m.role == "system") {
      if (i == 0) {
        out += "<|im_start|>system\n";
        out += content;
        out += "<|im_end|>\n";
      }
    } else if (m.role == "user") {
      out += "<|im_start|>user\n";
      out += content;
      out += "<|im_end|>\n";
    } else if (m.role == "assistant") {
      std::string body = content;
      const size_t end_think = body.rfind("</think>");
      if (end_think != std::string::npos) {
        body = body.substr(end_think + 8);
        size_t s = 0;
        while (s < body.size() && body[s] == '\n') ++s;
        body = body.substr(s);
      }
      out += "<|im_start|>assistant\n<think>\n\n</think>\n\n";
      out += body;
      out += "<|im_end|>\n";
    } else if (m.role == "tool") {
      out += "<|im_start|>user\n<tool_response>\n";
      out += content;
      out += "\n</tool_response><|im_end|>\n";
    }
  }
  if (add_generation_prompt) {
    out += "<|im_start|>assistant\n";
    if (enable_thinking) {
      out += "<think>\n";
    } else {
      out += "<think>\n\n</think>\n\n";
    }
  }
  return out;
}

bool MiniCpmTokenizer::is_stop_token(int32_t id) const noexcept {
  if (id < 0) return true;
  if (static_cast<uint32_t>(id) == eos_id_) return true;
  if (im_end_id_ >= 0 && id == im_end_id_) return true;
  if (endoftext_id_ >= 0 && id == endoftext_id_) return true;
  return false;
}

} // namespace felsic::omni
