#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "../src/gguf.h"
#include "../src/tokenizer.h"
#include "../src/model.h"
#include "../src/chat.h"

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.gguf> [prompt]\n", argv[0]);
        return 1;
    }

    const char* model_path = argv[1];
    const char* user_prompt = argc > 2 ? argv[2] : "What is 2 + 2? Answer in one word.";

    GGUFContext ctx = {0};
    if (gguf_open(&ctx, model_path) != 0) return 1;
    if (gguf_mmap(&ctx) != 0) return 1;

    Tokenizer tok = {0};
    if (tokenizer_open(&tok, &ctx) != 0) return 1;

    Model model = {0};
    if (model_init(&model, &ctx) != 0) return 1;

    // Build a ChatML prompt and encode it
    char prompt_buf[4096];
    build_chat_prompt(prompt_buf, sizeof(prompt_buf),
                      (char*)SYSTEM_PROMPT, (char*)user_prompt, 1);

    Token    prompt_tokens[1024];
    uint32_t n_prompt = 0;
    tokenizer_encode(&tok, prompt_buf, prompt_tokens, &n_prompt);

    printf("\n===== prompt =====\n%s\n", prompt_buf);
    printf("===== %u prompt tokens =====\n", n_prompt);

    // Prefill
    uint32_t pos = 0;
    float*   logits = NULL;
    for (uint32_t i = 0; i < n_prompt; i++) {
        logits = forward(&model, prompt_tokens[i].id, pos++);
    }

    // Greedy generation, up to 32 tokens
    printf("\n===== greedy generation =====\nAssistant: ");
    fflush(stdout);

    uint32_t prev = prompt_tokens[n_prompt - 1].id;
    for (int n = 0; n < 32; n++) {
        logits = forward(&model, prev, pos++);

        // argmax
        uint32_t argmax   = 0;
        float    argmax_v = -INFINITY;
        for (uint32_t v = 0; v < model.config.vocab_size; v++) {
            if (logits[v] > argmax_v) { argmax_v = logits[v]; argmax = v; }
        }

        if (argmax == tok.eos_id) { printf(" [EOS]"); break; }

        Token tk = tok.vocab[argmax];
        char  piece[512] = {0};
        tokenizer_decode(&tok, &tk, 1, piece);
        if (piece[0]) { printf("%s", piece); fflush(stdout); }

        prev = argmax;
    }
    printf("\n");

    model_free(&model);
    tokenizer_close(&tok);
    gguf_close(&ctx);
    return 0;
}
