#ifndef DEQUANTIZE_H
#define DEQUANTIZE_H

#include <stdint.h>
#include "utils.h"
#include "types.h"

void dequantize_Q4_K(const void* src, float* dst, uint64_t n_elements);
void dequantize_Q8_0(const void* src, float* dst, uint64_t n_elements);

#endif