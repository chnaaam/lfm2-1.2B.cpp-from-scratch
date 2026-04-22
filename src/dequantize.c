#include "./dequantize.h"
#include <string.h>

static inline float decode_Q4_k_scale(const uint8_t* scales, int i) {
    uint8_t lo = scales[i] & 0x3f;
    uint8_t hi = (scales[8 + (i / 2)] >> ((i & 1) * 4)) & 0x0f;
    return (float)(lo | (hi << 6));
}

static inline float decode_Q4_k_min(const uint8_t* scales, int i) {
    uint8_t lo = scales[i] >> 6;
    uint8_t hi = (scales[8 + (i / 2)] >> ((i & 1) * 4 + 2)) & 0x03;
    return (float)(lo | (hi << 2));
}

void dequantize_Q8_0(const void* src, float* dst, uint64_t n_elements) {
    const BlockQ8_0* blocks = (const BlockQ8_0*)src;
    uint64_t n_blocks = n_elements / Q8_0_BLOCK_SIZE;

    for (uint64_t b = 0; b < n_blocks; b++) {
        float delta = convert_fp16_to_float32(blocks[b].delta);
        for (int i = 0; i < Q8_0_BLOCK_SIZE; i++) {
            dst[b * Q8_0_BLOCK_SIZE + i] = delta * blocks[b].qs[i];
        }
    }
}

void dequantize_Q4_K(const void* src, float* dst, uint64_t n_elements) {
    const BlockQ4_K* blocks = (const BlockQ4_K*)src;
    uint64_t n_blocks = n_elements / Q4_K_BLOCK_SIZE;

    for (uint64_t b = 0; b < n_blocks; b++) {
        float d    = convert_fp16_to_float32(blocks[b].d);
        float dmin = convert_fp16_to_float32(blocks[b].dmin);

        // super-block 하나 = 256 elements
        for (int sub = 0; sub < 8; sub++) {
            float scale = d    * decode_Q4_k_scale(blocks[b].scales, sub);
            float min   = dmin * decode_Q4_k_min  (blocks[b].scales, sub);

            const uint8_t* qs = blocks[b].qs + sub * 16;

            // sub-block 하나 = 32 elements
            for (int k = 0; k < 16; k++) {
                uint8_t packed = qs[k];

                uint8_t q0 = packed & 0x0f;
                uint8_t q1 = packed >> 4;

                uint64_t base = b * Q4_K_BLOCK_SIZE + sub * 32 + k * 2;

                dst[base + 0] = scale * (float)q0 - min;
                dst[base + 1] = scale * (float)q1 - min;
            }
        }
    }
}