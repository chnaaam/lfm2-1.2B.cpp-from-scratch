#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/gguf.h"
#include "../src/tokenizer.h"

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr,
            "Usage: %s <model.gguf>\n",
            argv[0]);
        return 1;
    }

    const char* model_path  = argv[1];

    // ── 1. Load GGUF ──────────────────────────────────────────
    GGUFContext ctx = {0};
    if (gguf_open(&ctx, model_path) != 0) return 1;

    // ── 2. Tokenizer ─────────────────────────────────────────
    Tokenizer tok = {0};
    if (tokenizer_open(&tok, &ctx) != 0) return 1;

    // ── 3. encode text to tokens ──────────────────────────
    const char* text = "hello world";
    Token tokens[1024];
    uint32_t n_tokens = 0;
    tokenizer_encode(&tok, text, tokens, &n_tokens);
    printf("Encoded tokens: ");
    for(uint32_t i = 0 ; i < n_tokens ; i++){
        printf("%d ", tokens[i].id);
    }
    printf("\n");

    // ── 4. decode tokens to text ──────────────────────────
    char decoded_text[1024];
    tokenizer_decode(&tok, tokens, n_tokens, decoded_text);
    printf("Decoded text: %s\n", decoded_text);

    // ── 5. clean up ───────────────────────────────────────────────
    tokenizer_close(&tok);
    gguf_close(&ctx);

    return 0;
}