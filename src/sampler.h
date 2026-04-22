#ifndef SAMPLER_H
#define SAMPLER_H

#include <stdint.h>

typedef struct {
    float    temperature;  // 0.0 = argmax, 1.0 = 기본
    float    top_p;        // nucleus sampling (0.0 = 비활성)
    uint64_t rng;          // xorshift64 state
} Sampler;

void     sampler_init(Sampler* s, float temperature, float top_p, uint64_t seed);
uint32_t sampler_sample(Sampler* s, float* logits, uint32_t vocab_size);

#endif // SAMPLER_H