#ifndef OPS_H
#define OPS_H

#include <stdint.h>
#include <stddef.h>
#include "./types.h"
#include "./gguf.h"

void rmsnorm(float* out, const float* x, const float* weight, int size);
void rmsnorm_eps(float* out, const float* x, const float* weight, int size, float eps);

// ----------------------------------------------------------------
// matmul
// ----------------------------------------------------------------
// Dispatch matmul
// w: QuantTensor (any type), x: float, out: float
// ----------------------------------------------------------------

void matmul(float* out, const float* x, const GGUFQuantTensor* w, int in_dim, int out_dim);

// ----------------------------------------------------------------
// 개별 커널 (테스트/연구용으로 노출)
// ----------------------------------------------------------------

void matmul_F32 (float* out, const float* x, const float* w, int in_dim, int out_dim);
void matmul_Q8_0(float* out, const float* x, const BlockQ8_0* w, int in_dim, int out_dim);
void matmul_Q4_0(float* out, const float* x, const BlockQ4_0* w, int in_dim, int out_dim);
void matmul_Q4_k(float* out, const float* x, const BlockQ4_K* w, int in_dim, int out_dim);
void matmul_Q6_k(float* out, const float* x, const BlockQ6_K* w, int in_dim, int out_dim);

// ----------------------------------------------------------------
// RoPE
// ----------------------------------------------------------------

void rope(float* q, float* k, int head_dim, int n_heads, int n_kv_heads, int pos);
void rope_base(float* q, float* k, int head_dim, int n_heads, int n_kv_heads, int pos, float base);

// ----------------------------------------------------------------
// Causal 1D depthwise convolution (per-channel, kernel = l_cache)
// state: (l_cache, dim)  — state[0] = current, state[k] = t - k
// weight: (l_cache, dim)
// out[c] = sum_{k=0..l_cache-1} weight[k][c] * state[k][c]
// ----------------------------------------------------------------

void causal_conv1d(float* out, const float* state, const float* weight, int l_cache, int dim);

// ----------------------------------------------------------------
// Softmax
// ----------------------------------------------------------------

void softmax(float* x, int size);

// ----------------------------------------------------------------
// SiLU
// ----------------------------------------------------------------

void silu(float* out, const float* gate, const float* up, int size);

#endif