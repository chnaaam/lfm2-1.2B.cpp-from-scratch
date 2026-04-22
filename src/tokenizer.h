#ifndef TOKENIZER_H
#define TOKENIZER_H

#include "gguf.h"

/*
tokenizer.ggml.model
tokenizer.ggml.pre
tokenizer.ggml.tokens
tokenizer.ggml.token_type
tokenizer.ggml.merges
tokenizer.ggml.eos_token_id
tokenizer.ggml.padding_token_id
tokenizer.chat_template
*/

typedef enum {
    TOKEN_TYPE_NORMAL  = 1,
    TOKEN_TYPE_UNKNOWN = 2,
    TOKEN_TYPE_CONTROL = 3,  // BOS, EOS 등
    TOKEN_TYPE_USER_DEFINED = 4,
    TOKEN_TYPE_UNUSED  = 5,
    TOKEN_TYPE_BYTE    = 6,
} TokenType;  // GGUF Spec : https://github.com/ggml-org/llama.cpp/blob/e21cdc11a0461d8b0cbd28cc356d993bf6be7282/include/llama.h#L94

typedef struct {
    char*   left;
    char*   right;
} BPEMerge;

// for bsearch : text -> id mapping
typedef struct {
    const char* text;
    uint32_t    id;
} TokenIndex;

typedef struct {
    char*     text;   // tokens
    TokenType type;
    uint32_t  id;     // vocab index
} Token;

typedef struct {
    Token*      vocab;        // id -> Token (size: vocab_size)
    TokenIndex* sorted;       // text -> id (for bsearch, sorted)
    BPEMerge*   merges;       // merges
    char        bytes_to_str[256][5]; // GPT-2 byte -> Unicode
    uint32_t    vocab_size;
    uint32_t    merges_size;
    uint32_t    eos_id;
    uint32_t    pad_id;
} Tokenizer;

// ── functions ──────────────────────────────────────────
int     tokenizer_open  (Tokenizer* t, GGUFContext* ctx);
void    tokenizer_close (Tokenizer* t);

void    tokenizer_encode(Tokenizer* t, const char* text, Token* tokens, uint32_t* n_tokens);
void    tokenizer_decode(Tokenizer* t, const Token* tokens, uint32_t n_tokens, char* text);

#endif  // TOKENIZER_H