#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace monolith {

// Fail-closed HuggingFace ByteLevel BPE + NFC tokenizer matching Monolith LM v2
// (`normalizer: NFC`, `pre_tokenizer: ByteLevel(add_prefix_space=false, use_regex=true)`,
// literal special-token handling so `<s>`, `</s>`, `<pad>`, `<unk>` in user text are
// never interpreted as control tokens).
class LinferTokenizer {
public:
    LinferTokenizer() = default;

    bool loadFromFile(const std::string& json_path);
    bool loadFromJsonBytes(const uint8_t* data, size_t len);
    void clear();

    bool isLoaded() const { return loaded_; }
    int32_t vocabSize() const { return static_cast<int32_t>(id_to_bytes_.size()); }
    int32_t bosId() const { return bos_id_; }
    int32_t eosId() const { return eos_id_; }
    const std::string& sha256() const { return sha256_; }
    int profileId() const { return profile_id_; }

    // Tokenizes UTF-8 input (NFC-normalized upstream, literal special tokens).
    std::vector<int32_t> encode(const std::string& text, bool add_bos) const;

    // Decodes a single token ID back to its raw UTF-8 byte piece.
    const std::string& tokenBytes(int32_t token_id) const;

private:
    struct MergeEntry {
        uint32_t rank = 0;
        int32_t merged_id = -1;
    };

    bool loaded_ = false;
    int profile_id_ = 0;
    int32_t bos_id_ = 1;
    int32_t eos_id_ = 2;
    std::string sha256_;
    std::array<int32_t, 256> byte_to_id_{};
    std::vector<std::string> id_to_bytes_;
    std::unordered_map<uint64_t, MergeEntry> merges_;

    std::vector<int32_t> encodeBpePiece(const std::string& piece_utf8) const;
};

}  // namespace monolith
