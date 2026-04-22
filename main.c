#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
    #include <omp.h>
#endif

#include "./src/gguf.h"
#include "./src/tokenizer.h"
#include "./src/model.h"
#include "./src/sampler.h"
#include "./src/chat.h"

#define MAX_NEW_TOKENS 256
#define MAX_PROMPT_TOKENS 4096

static double time_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr,
            "Usage: %s <model.gguf> "
            "[temperature=0.8] [top_p=0.9] [max_tokens=256]\n",
            argv[0]);
        return 1;
    }

#ifdef _OPENMP
    int n_threads = omp_get_num_procs();
    omp_set_num_threads(n_threads);
    printf("OpenMP: using %d threads\n", n_threads);
#endif

    const char* model_path  = argv[1];
    float       temperature = argc > 2 ? atof(argv[2]) : 0.8f;
    float       top_p       = argc > 3 ? atof(argv[3]) : 0.9f;
    int         max_tokens  = argc > 4 ? atoi(argv[4]) : MAX_NEW_TOKENS;

    // ── 1. Load GGUF (header + metadata + tensor info, then mmap data) ──
    GGUFContext ctx = {0};
    if (gguf_open(&ctx, model_path) != 0) return 1;
    if (gguf_mmap(&ctx) != 0) return 1;

    // ── 2. Tokenizer ────────────────────────────────────────────────────
    Tokenizer tok = {0};
    if (tokenizer_open(&tok, &ctx) != 0) return 1;

    // ── 3. Model ────────────────────────────────────────────────────────
    Model model = {0};
    if (model_init(&model, &ctx) != 0) return 1;

    // ── 4. Sampler ──────────────────────────────────────────────────────
    Sampler sampler;
    sampler_init(&sampler, temperature, top_p, (uint64_t)time(NULL));

    // ── 5. Chat loop ────────────────────────────────────────────────────
    uint32_t pos           = 0;
    int      is_first_turn = 1;
    char     user_input[2048];
    char     prompt_buf[4096];

    Token    prompt_tokens[MAX_PROMPT_TOKENS];
    uint32_t n_prompt_tokens = 0;

    while (1) {
        printf("\nUser: ");
        fflush(stdout);

        if (!fgets(user_input, sizeof(user_input), stdin)) break;
        user_input[strcspn(user_input, "\n")] = '\0';
        if (strcmp(user_input, "exit") == 0) break;
        if (user_input[0] == '\0') continue;

        // 5.1 Apply chat template
        build_chat_prompt(prompt_buf, sizeof(prompt_buf),
                          (char*)SYSTEM_PROMPT, user_input, is_first_turn);
        is_first_turn = 0;

        // 5.2 Encode prompt
        n_prompt_tokens = 0;
        tokenizer_encode(&tok, prompt_buf, prompt_tokens, &n_prompt_tokens);
        if (n_prompt_tokens == 0) continue;

        // 5.3 Prefill
        for (uint32_t i = 0; i < n_prompt_tokens; i++) {
            forward(&model, prompt_tokens[i].id, pos++);
        }
        uint32_t prev_token = prompt_tokens[n_prompt_tokens - 1].id;

        // 5.4 Generate
        printf("Assistant: ");
        fflush(stdout);

        double   t_start = time_now();
        uint32_t n_new   = 0;
        for (int n = 0; n < max_tokens; n++) {
            float*   logits = forward(&model, prev_token, pos);
            uint32_t next   = sampler_sample(&sampler, logits, model.config.vocab_size);
            pos++;
            n_new++;

            if (next == tok.eos_id) break;

            // Decode this single token: lookup in vocab and decode 1-token sequence.
            Token piece_tok = tok.vocab[next];
            char  piece[512] = {0};
            tokenizer_decode(&tok, &piece_tok, 1, piece);
            if (piece[0]) { printf("%s", piece); fflush(stdout); }

            prev_token = next;
        }
        printf("\n");

        double t_end   = time_now();
        double elapsed = t_end - t_start;
        if (elapsed > 0.0 && n_new > 0) {
            printf("[speed : %.2f tokens/sec]\n", (double)n_new / elapsed);
        }
    }

    // ── 6. Cleanup ──────────────────────────────────────────────────────
    model_free(&model);
    tokenizer_close(&tok);
    gguf_close(&ctx);

    return 0;
}
