#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tokenizer.h"


// ----------------------------------------------------------------
// bsearch comparator
// ----------------------------------------------------------------

static int compare_token_index(const void* a, const void* b) {
    return strcmp(((const TokenIndex*)a)->text,
                  ((const TokenIndex*)b)->text);
}

// ----------------------------------------------------------------
// find merge priority
// ----------------------------------------------------------------
// find merge priority: return the index of the (left, right) pair in the merges array
// if not found, return UINT32_MAX
static uint32_t find_merge_priority(Tokenizer* t, const char* left, const char* right) {
    for (uint32_t i = 0; i < t->merges_size; i++) {
        if (strcmp(t->merges[i].left, left) == 0 &&
            strcmp(t->merges[i].right, right) == 0) {
            return i;
        }
    }
    return UINT32_MAX;
}

// ----------------------------------------------------------------
// vocab lookup
// ----------------------------------------------------------------
// lookup the id of the token in the vocab
// if not found, return 0
static uint32_t vocab_lookup(Tokenizer* t, const char* text) {
    TokenIndex key = { .text = text };
    TokenIndex* result = (TokenIndex*)bsearch(&key, t->sorted, t->vocab_size, sizeof(TokenIndex), compare_token_index);
    return result ? result->id : 0;
}

// gpt2_bytes_to_unicode[byte] = unicode codepoint
// 33~126, 161~172, 174~255 → 그대로
// 나머지 (0~32, 127~160, 173) → 256부터 순서대로 매핑
static void build_byte_to_unicode(char byte_to_str[256][5]) {
    // GPT-2 기준 매핑 테이블
    int codepoints[256];
    int n = 0;

    // 33~126 (printable ASCII)
    for (int i = 33; i <= 126; i++) codepoints[i] = i;
    // 161~172
    for (int i = 161; i <= 172; i++) codepoints[i] = i;
    // 174~255
    for (int i = 174; i <= 255; i++) codepoints[i] = i;

    // 나머지 바이트 → 256부터 순서대로
    int next = 256;
    for (int i = 0; i < 256; i++) {
        if (!((i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255))) {
            codepoints[i] = next++;
        }
    }

    // codepoint → UTF-8 문자열로 변환
    for (int i = 0; i < 256; i++) {
        int cp = codepoints[i];
        if (cp < 0x80) {
            byte_to_str[i][0] = cp;
            byte_to_str[i][1] = '\0';
        } else if (cp < 0x800) {
            byte_to_str[i][0] = 0xC0 | (cp >> 6);
            byte_to_str[i][1] = 0x80 | (cp & 0x3F);
            byte_to_str[i][2] = '\0';
        } else {
            byte_to_str[i][0] = 0xE0 | (cp >> 12);
            byte_to_str[i][1] = 0x80 | ((cp >> 6) & 0x3F);
            byte_to_str[i][2] = 0x80 | (cp & 0x3F);
            byte_to_str[i][3] = '\0';
        }
    }
}

// GPT-2 unicode 문자열 → raw bytes로 변환
// ex) "Ġhello" → " hello"
static void decode_piece(Tokenizer* t, const char* piece, char* out, int* out_len) {
    *out_len = 0;
    const char* p = piece;

    while (*p) {
        // UTF-8 한 글자 읽기
        unsigned char c = (unsigned char)*p;
        int bytes = (c >= 0xF0) ? 4 : (c >= 0xE0) ? 3 : (c >= 0xC0) ? 2 : 1;

        char ch[5] = {0};
        memcpy(ch, p, bytes);
        p += bytes;

        // byte_to_str 테이블에서 역조회: ch == byte_to_str[i] 인 i 찾기
        int found = 0;
        for (int i = 0; i < 256; i++) {
            if (strcmp(t->bytes_to_str[i], ch) == 0) {
                out[(*out_len)++] = (char)(uint8_t)i;
                found = 1;
                break;
            }
        }

        // 매핑에 없으면 그대로 복사 (이미 raw byte인 경우)
        if (!found) {
            memcpy(out + *out_len, ch, bytes);
            *out_len += bytes;
        }
    }
}

int tokenizer_open(Tokenizer* t, GGUFContext* ctx){
    GGUFMetadataKV* kv_model = gguf_find_metadata_kv(ctx, "tokenizer.ggml.model");
    
    if(kv_model == NULL){
        fprintf(stderr, "Failed to find tokenizer.ggml.model metadata\n");
        return -1;
    }
    
    // !! LFM2 tokenizer model is "gpt2"
    if(strcmp(kv_model->value.string.data, "gpt2") != 0){
        fprintf(stderr, "Unsupported tokenizer model: %s\n", kv_model->value.string.data);
        return -1;
    }

    GGUFMetadataKV* kv_pre              = gguf_find_metadata_kv(ctx, "tokenizer.ggml.pre");
    GGUFMetadataKV* kv_tokens           = gguf_find_metadata_kv(ctx, "tokenizer.ggml.tokens");
    GGUFMetadataKV* kv_token_type       = gguf_find_metadata_kv(ctx, "tokenizer.ggml.token_type");
    GGUFMetadataKV* kv_merges           = gguf_find_metadata_kv(ctx, "tokenizer.ggml.merges");
    GGUFMetadataKV* kv_eos_token_id     = gguf_find_metadata_kv(ctx, "tokenizer.ggml.eos_token_id");
    GGUFMetadataKV* kv_padding_token_id = gguf_find_metadata_kv(ctx, "tokenizer.ggml.padding_token_id");

    GGUFArray* tokens = &kv_tokens->value.array;
    GGUFArray* types  = &kv_token_type->value.array;
    GGUFArray* merges = &kv_merges->value.array;

    if (kv_tokens == NULL || kv_token_type == NULL || kv_merges == NULL) {
        fprintf(stderr, "Missing required tokenizer metadata\n");
        return -1;
    }

    t->vocab_size = tokens->count;
    t->vocab      = (Token*)malloc(t->vocab_size * sizeof(Token));
    t->sorted     = (TokenIndex*)malloc(t->vocab_size * sizeof(TokenIndex));

    for(uint32_t i = 0 ; i < t->vocab_size ; i++){
        t->vocab[i].id = i;
        t->vocab[i].text = tokens->values[i].string.data;
        t->vocab[i].type = (TokenType)types->values[i].u32;

        t->sorted[i].text = t->vocab[i].text;
        t->sorted[i].id = i;
    }

    // sort the sorted array
    qsort(t->sorted, t->vocab_size, sizeof(TokenIndex), compare_token_index);

    // build the merges array
    t->merges_size = merges->count;
    t->merges = (BPEMerge*)malloc(t->merges_size * sizeof(BPEMerge));

    for(uint32_t i = 0 ; i < t->merges_size ; i++){
        // !! IMPORTANT !!
        // How to split merge_str into left and right:
        // 1. Find the first space character.
        // 2. Then insert a null terminator at the location of that space.
        //    - When reading a string, encountering a null terminator will make it appear as if the string is split.
        char* merge_str = strdup(merges->values[i].string.data);  // ex) hello -> he|llo
        char* space     = strchr(merge_str, ' ');  // find first space

        // replace space with null terminator
        *space = '\0';  
        
        t->merges[i].left = merge_str;
        t->merges[i].right = space + 1;
    }

    t->eos_id = kv_eos_token_id->value.u32;
    t->pad_id = kv_padding_token_id->value.u32;

    build_byte_to_unicode(t->bytes_to_str);

    return 0;
}

void tokenizer_close(Tokenizer* t) {
    if (t == NULL) return;

    // free the text of each token in the vocab
    if (t->vocab) {
        free(t->vocab);
        t->vocab = NULL;
    }

    // sorted is a pointer to the text of the vocab[i].text, so text is already freed
    // free the sorted array itself
    if (t->sorted) {
        free(t->sorted);
        t->sorted = NULL;
    }

    // merges: left is a copy of the strdup, right is a pointer to the same block
    // -> left only needs to be freed
    if (t->merges) {
        for (uint32_t i = 0; i < t->merges_size; i++) {
            free(t->merges[i].left);  // right points to the same block as left
        }
        free(t->merges);
        t->merges = NULL;
    }

    t->vocab_size = 0;
    t->merges_size   = 0;
    t->eos_id     = 0;
    t->pad_id     = 0;
}

// ----------------------------------------------------------------
// BPE-encode a single chunk of plain text (no special tokens) and append
// the resulting vocab ids to `tokens`/`total`.
// ----------------------------------------------------------------
static void bpe_encode_chunk(Tokenizer* t, const char* chunk_text, size_t chunk_total_len,
                             Token* tokens, uint32_t* total){
    // Split the input into whitespace-delimited words; the leading space of
    // each word is preserved so that GPT-2's "Ġ" prefix mapping kicks in.
    size_t i = 0;
    while (i < chunk_total_len) {
        size_t start = i;
        if (chunk_text[i] == ' ') i++;          // keep the leading space with the word
        while (i < chunk_total_len && chunk_text[i] != ' ') i++;

        size_t word_len = i - start;
        char   word[1024];
        if (word_len >= sizeof(word)) word_len = sizeof(word) - 1;
        memcpy(word, chunk_text + start, word_len);
        word[word_len] = '\0';

        // Per-byte expansion through the GPT-2 byte-to-unicode map.
        char*    pieces[1024];
        uint32_t len = 0;
        for (size_t q = 0; q < word_len; q++) {
            unsigned char byte = (unsigned char)word[q];
            pieces[len++] = strdup(t->bytes_to_str[byte]);
        }

        // Greedy BPE merge by priority (lowest merge index wins).
        while (1) {
            uint32_t best_priority = UINT32_MAX;
            uint32_t best_pos      = UINT32_MAX;
            for (uint32_t k = 0; k + 1 < len; k++) {
                for (uint32_t m = 0; m < t->merges_size; m++) {
                    if (strcmp(pieces[k],     t->merges[m].left)  == 0 &&
                        strcmp(pieces[k + 1], t->merges[m].right) == 0) {
                        if (m < best_priority) { best_priority = m; best_pos = k; }
                        break;
                    }
                }
            }
            if (best_pos == UINT32_MAX) break;

            char* merged = (char*)malloc(strlen(pieces[best_pos]) +
                                         strlen(pieces[best_pos + 1]) + 1);
            strcpy(merged, pieces[best_pos]);
            strcat(merged, pieces[best_pos + 1]);
            free(pieces[best_pos]);
            free(pieces[best_pos + 1]);
            pieces[best_pos] = merged;
            for (uint32_t k = best_pos + 1; k + 1 < len; k++) pieces[k] = pieces[k + 1];
            len--;
        }

        for (uint32_t k = 0; k < len; k++) {
            TokenIndex key = { .text = pieces[k] };
            TokenIndex* found = (TokenIndex*)bsearch(&key, t->sorted, t->vocab_size,
                                                    sizeof(TokenIndex), compare_token_index);
            uint32_t id = found ? found->id : 0;
            tokens[(*total)++] = t->vocab[id];
            free(pieces[k]);
        }
    }
}

// ----------------------------------------------------------------
// Encode `text` into a sequence of tokens.
//
// LFM2 uses ChatML control tokens of the form "<|...|>" (e.g. "<|im_start|>",
// "<|im_end|>"). These must be matched as a single vocab id and never broken
// up by BPE — otherwise the model never sees the role markers and produces
// garbage. We therefore scan for "<|...|>" runs first, look them up directly,
// and BPE-encode only the plain-text segments around them.
// ----------------------------------------------------------------
void tokenizer_encode(Tokenizer* t, const char* text, Token* tokens, uint32_t* n_tokens){
    uint32_t total  = 0;
    const char* p   = text;
    const char* run = text;       // start of the current plain-text run

    while (*p) {
        if (p[0] == '<' && p[1] == '|') {
            const char* end = strstr(p, "|>");
            if (end) {
                size_t spec_len = (size_t)(end + 2 - p);
                char   spec[64];
                if (spec_len < sizeof(spec)) {
                    memcpy(spec, p, spec_len);
                    spec[spec_len] = '\0';

                    TokenIndex  key   = { .text = spec };
                    TokenIndex* found = (TokenIndex*)bsearch(&key, t->sorted, t->vocab_size,
                                                             sizeof(TokenIndex),
                                                             compare_token_index);
                    if (found) {
                        // Flush plain-text run up to here, then emit the special token.
                        if (p > run) bpe_encode_chunk(t, run, (size_t)(p - run),
                                                      tokens, &total);
                        tokens[total++] = t->vocab[found->id];
                        p   = end + 2;
                        run = p;
                        continue;
                    }
                }
            }
        }
        p++;
    }

    if (p > run) bpe_encode_chunk(t, run, (size_t)(p - run), tokens, &total);

    *n_tokens = total;
}

void tokenizer_decode(Tokenizer* t, const Token* tokens, uint32_t n_tokens, char* out_text) {
    int pos = 0;

    for (uint32_t i = 0; i < n_tokens; i++) {
        const char* piece = tokens[i].text;

        // BOS, EOS, 컨트롤 토큰은 스킵
        if (tokens[i].type == TOKEN_TYPE_CONTROL) continue;

        // BYTE 타입 토큰: "<0xXX>" 형태 → raw byte로 변환
        // ex) "<0x0A>" → '\n'
        if (tokens[i].type == TOKEN_TYPE_BYTE) {
            if (strlen(piece) == 6 &&
                piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' && piece[5] == '>') {
                char hex[3] = { piece[3], piece[4], '\0' };
                out_text[pos++] = (char)strtol(hex, NULL, 16);
            }
            continue;
        }

        // 일반 토큰: GPT-2 unicode → raw bytes
        char decoded[256];
        int decoded_len = 0;
        decode_piece(t, piece, decoded, &decoded_len);
        memcpy(out_text + pos, decoded, decoded_len);
        pos += decoded_len;
    }

    out_text[pos] = '\0';
}