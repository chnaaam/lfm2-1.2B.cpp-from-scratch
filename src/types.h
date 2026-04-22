#ifndef TYPES_H
#define TYPES_H

#include <stdint.h>

#define Q8_0_BLOCK_SIZE  32
#define Q4_0_BLOCK_SIZE  32
#define Q4_K_BLOCK_SIZE  256   // super-block
#define Q6_K_BLOCK_SIZE  256

typedef struct {
    uint16_t delta;
    int8_t   qs[Q8_0_BLOCK_SIZE];
} BlockQ8_0;                                        // 34 bytes

typedef struct {
    uint16_t delta;
    uint8_t  qs[Q4_0_BLOCK_SIZE / 2];               // nibble packed
} BlockQ4_0;                                        // 18 bytes

typedef struct {
    uint8_t  qs[Q4_K_BLOCK_SIZE / 2];               // 4-bit values
    uint8_t  scales[12];                            // 6-bit scales × 8 + 4-bit × 4
    uint16_t d;                                     // super scale (f16)
    uint16_t dmin;                                  // super min (f16)
} BlockQ4_K;                                        // 144 bytes

typedef struct {
    uint8_t  ql[Q6_K_BLOCK_SIZE / 2];               // lower 4 bits
    uint8_t  qh[Q6_K_BLOCK_SIZE / 4];               // upper 2 bits
    int8_t   scales[Q6_K_BLOCK_SIZE / 16];          // 8 scales
    uint16_t d;                                     // super scale (f16)
} BlockQ6_K;  



#endif // TYPES_H