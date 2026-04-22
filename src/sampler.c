#include "./sampler.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>

// ----------------------------------------------------------------
// xorshift64 RNG
// ----------------------------------------------------------------

static uint64_t rng_next(uint64_t* state) {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    return *state;
}

// [0, 1) uniform float
static float rng_float(uint64_t* state) {
    return (float)(rng_next(state) >> 11) / (float)(1ULL << 53);
}

// ----------------------------------------------------------------
// samplerInit
// ----------------------------------------------------------------

void sampler_init(Sampler* s, float temperature, float top_p, uint64_t seed) {
    s->temperature = temperature;
    s->top_p       = top_p;
    s->rng         = (seed == 0) ? 0xdeadbeefcafe1234ULL : seed;
}

// ----------------------------------------------------------------
// argmax
// ----------------------------------------------------------------

static uint32_t argmax(const float* logits, uint32_t n) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < n; i++)
        if (logits[i] > logits[best]) best = i;
    return best;
}

// ----------------------------------------------------------------
// top-p sampling 보조 구조 + comparator
// ----------------------------------------------------------------

typedef struct {
    float    prob;
    uint32_t id;
} ProbIndex;

static int cmp_prob_desc(const void* a, const void* b) {
    float pa = ((const ProbIndex*)a)->prob;
    float pb = ((const ProbIndex*)b)->prob;
    if (pa > pb) return -1;
    if (pa < pb) return  1;
    return 0;
}

// ----------------------------------------------------------------
// samplerSample
// ----------------------------------------------------------------

uint32_t sampler_sample(Sampler* s, float* logits, uint32_t vocab_size) {
    // 1. argmax (temperature == 0)
    if (s->temperature == 0.0f)
        return argmax(logits, vocab_size);

    // 2. temperature 적용 → softmax
    for (uint32_t i = 0; i < vocab_size; i++)
        logits[i] /= s->temperature;

    // softmax (수치 안정)
    float max_val = -FLT_MAX;
    for (uint32_t i = 0; i < vocab_size; i++)
        if (logits[i] > max_val) max_val = logits[i];

    float sum = 0.0f;
    for (uint32_t i = 0; i < vocab_size; i++) {
        logits[i] = expf(logits[i] - max_val);
        sum += logits[i];
    }
    for (uint32_t i = 0; i < vocab_size; i++)
        logits[i] /= sum;

    // 3. top-p 비활성 → multinomial
    if (s->top_p <= 0.0f || s->top_p >= 1.0f) {
        float r = rng_float(&s->rng);
        float cum = 0.0f;
        for (uint32_t i = 0; i < vocab_size; i++) {
            cum += logits[i];
            if (r < cum) return i;
        }
        return vocab_size - 1;
    }

    // 4. top-p (nucleus) sampling
    ProbIndex* pi = malloc(vocab_size * sizeof(ProbIndex));
    if (!pi) return argmax(logits, vocab_size);

    for (uint32_t i = 0; i < vocab_size; i++) {
        pi[i].prob = logits[i];
        pi[i].id   = i;
    }
    qsort(pi, vocab_size, sizeof(ProbIndex), cmp_prob_desc);

    // cumulative sum이 top_p 넘는 지점까지 잘라냄
    float cum = 0.0f;
    uint32_t last = 0;
    for (uint32_t i = 0; i < vocab_size; i++) {
        cum += pi[i].prob;
        last = i;
        if (cum >= s->top_p) break;
    }

    // 잘라낸 범위에서 multinomial
    float r = rng_float(&s->rng) * cum;
    cum = 0.0f;
    uint32_t result = pi[last].id;
    for (uint32_t i = 0; i <= last; i++) {
        cum += pi[i].prob;
        if (r < cum) { result = pi[i].id; break; }
    }

    free(pi);
    return result;
}