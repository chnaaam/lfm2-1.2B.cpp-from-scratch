#include "./ops.h"
#include "./utils.h"

#include <math.h>
#include <float.h>
#include <string.h>
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif

void rmsnorm(float* out, const float* x, const float* weight, int size){
    rmsnorm_eps(out, x, weight, size, 1e-5f);
}

void rmsnorm_eps(float* out, const float* x, const float* weight, int size, float eps){
    // rms = sqrt(mean(x^2) + eps)
    float ss = 0.0f;
    for(int i = 0 ; i < size ; i++){
        ss += x[i] * x[i];
    }

    ss = 1.0f / sqrtf(ss / (float)size + eps);

    for(int i = 0 ; i < size ; i++){
        out[i] = x[i] * ss * weight[i];
    }
}

// void matmul(float* out, const float* x, const float* w, int inDim, int outDim){
//     #pragma omp parallel for schedule(static)
//     for(int i = 0 ; i < outDim ; i++){
//         float acc = 0.0f;
//         const float* row = w + (size_t)i * inDim;

//         for(int j = 0 ; j < inDim ; j++){
//             acc += row[j] * x[j];
//         }

//         out[i] = acc;
//     }
// }

void matmul(float* out, const float* x, const GGUFQuantTensor* w, int in_dim, int out_dim){
    switch (w->type) {
        case GGML_TYPE_F32:
            matmul_F32 (out, x, (const float*)w->data, in_dim, out_dim);
            break;
        case GGML_TYPE_Q8_0:
            matmul_Q8_0(out, x, (const BlockQ8_0*)w->data, in_dim, out_dim);
            break;
        case GGML_TYPE_Q4_0:
            matmul_Q4_0(out, x, (const BlockQ4_0*)w->data, in_dim, out_dim);
            break;
        case GGML_TYPE_Q4_K:
            matmul_Q4_k(out, x, (const BlockQ4_K*)w->data, in_dim, out_dim);
            break;
        case GGML_TYPE_Q6_K:
            matmul_Q6_k(out, x, (const BlockQ6_K*)w->data, in_dim, out_dim);
            break;
        default:
            fprintf(stderr, "Error: unsupported quant type %d\n", w->type);
            break;
    }
}

void matmul_F32(float* out, const float* x, const float* w, int in_dim, int out_dim){
    #pragma omp parallel for schedule(static) // outDim번의 작업을 스레드들이 균등하게 나누어 처리
    for (int i = 0; i < out_dim; i++) {
        float acc = 0.0f;
        const float* row = w + (size_t)i * in_dim;
        for (int j = 0; j < in_dim; j++)
            acc += row[j] * x[j];
        out[i] = acc;
    }
}

void matmul_Q8_0(float* out, const float* x, const BlockQ8_0* w, int in_dim, int out_dim){
    int n_blocks = in_dim / Q8_0_BLOCK_SIZE;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < out_dim; i++) {
        float acc = 0.0f;
        const BlockQ8_0* row = w + (size_t)i * n_blocks;
        for (int b = 0; b < n_blocks; b++) {
            float delta = convert_fp16_to_float32(row[b].delta);
            float block_acc = 0.0f;
            const float* xb = &x[b * Q8_0_BLOCK_SIZE];
            for (int k = 0; k < Q8_0_BLOCK_SIZE; k++)
                block_acc += (float)row[b].qs[k] * xb[k];
            acc += delta * block_acc;
        }
        out[i] = acc;
    }
}

void matmul_Q4_0(float* out, const float* x, const BlockQ4_0* w, int in_dim, int out_dim){
    int n_blocks = in_dim / Q4_0_BLOCK_SIZE;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < out_dim; i++) {
        float acc = 0.0f;
        const BlockQ4_0* row = w + (size_t)i * n_blocks;
        for (int b = 0; b < n_blocks; b++) {
            float delta = convert_fp16_to_float32(row[b].delta);
            float block_acc = 0.0f;
            const float* xb = x + b * Q4_0_BLOCK_SIZE;
            for (int k = 0; k < Q4_0_BLOCK_SIZE / 2; k++) {
                // 한 바이트에 두 값
                int8_t lo = (int8_t)((row[b].qs[k] & 0x0f) - 8);
                int8_t hi = (int8_t)((row[b].qs[k] >>   4) - 8);
                block_acc += (float)lo * xb[k * 2];
                block_acc += (float)hi * xb[k * 2 + 1];
            }
            acc += delta * block_acc;
        }
        out[i] = acc;
    }
}

// ----------------------------------------------------------------
// Q4_K fused matmul
// super-block(256) = 8 sub-blocks(32) × 4bit
// scales 자체도 6bit quantized
// ----------------------------------------------------------------

// 6-bit scale 해석 헬퍼
static inline float decode_Q4_k_scale(const uint8_t* scales, int i) {
    // llama.cpp 스펙: scales[0..7]에 6bit × 8개 packed
    // 상위 4bit는 scales[8..11]에 추가로 packed
    uint8_t lo = scales[i] & 0x3f;
    uint8_t hi = (scales[8 + (i / 2)] >> ((i & 1) * 4)) & 0x0f;
    return (float)(lo | (hi << 6));
}

static inline float decode_Q4_k_min(const uint8_t* scales, int i) {
    uint8_t lo = scales[i] >> 6;
    uint8_t hi = (scales[8 + (i / 2)] >> ((i & 1) * 4 + 2)) & 0x03;  // 나머지 2bit
    return (float)(lo | (hi << 2));
}

void matmul_Q4_k(float* out, const float* x, const BlockQ4_K* w, int in_dim, int out_dim){
    // super-block 1개 = 256 elements
    int n_blocks = in_dim / Q4_K_BLOCK_SIZE;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < out_dim; i++) {
        float acc = 0.0f;
        const BlockQ4_K* row = w + (size_t)i * n_blocks;

        for (int b = 0; b < n_blocks; b++) {
            float d    = convert_fp16_to_float32(row[b].d);
            float dmin = convert_fp16_to_float32(row[b].dmin);

            const float* xb = x + b * Q4_K_BLOCK_SIZE;

            // super-block 내 8개 sub-block (각 32 elements)
            for (int sub = 0; sub < 8; sub++) {
                float scale = d    * decode_Q4_k_scale(row[b].scales, sub);
                float min   = dmin * decode_Q4_k_min  (row[b].scales, sub);

                const uint8_t* qs = row[b].qs + sub * (Q4_K_BLOCK_SIZE / 2 / 8);
                const float*   xs = xb + sub * 32;

                float sub_acc = 0.0f;
                for (int k = 0; k < 16; k++) {
                    int8_t lo = (int8_t)(qs[k] & 0x0f);
                    int8_t hi = (int8_t)(qs[k] >>   4);
                    sub_acc += (float)lo * xs[k * 2];
                    sub_acc += (float)hi * xs[k * 2 + 1];
                }
                acc += scale * sub_acc - min * 32.0f;
            }
        }
        out[i] = acc;
    }
}

void matmul_Q6_k(float* out, const float* x, const BlockQ6_K* w, int in_dim, int out_dim){
    int n_blocks = in_dim / Q6_K_BLOCK_SIZE;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < out_dim; i++) {
        float acc = 0.0f;
        const BlockQ6_K* row = w + (size_t)i * n_blocks;

        for (int b = 0; b < n_blocks; b++) {
            float d = convert_fp16_to_float32(row[b].d);
            const float* xb = x + b * Q6_K_BLOCK_SIZE;

            // 16개 sub-group (각 16 elements)
            for (int sub = 0; sub < 16; sub++) {
                float scale = d * (float)row[b].scales[sub];
                float sub_acc = 0.0f;

                for (int k = 0; k < 16; k++) {
                    int idx = sub * 16 + k;
                    // lower 4bit
                    uint8_t lo4 = (idx % 2 == 0)
                                  ? (row[b].ql[idx / 2] & 0x0f)
                                  : (row[b].ql[idx / 2] >>   4);
                    // upper 2bit
                    uint8_t hi2 = (row[b].qh[idx / 4] >> ((idx % 4) * 2)) & 0x03;
                    int8_t val  = (int8_t)((lo4 | (hi2 << 4)) - 32);
                    sub_acc += (float)val * xb[idx];
                }
                acc += scale * sub_acc;
            }
        }
        out[i] = acc;
    }
}

void rope(float* q, float* k, int head_dim, int n_heads, int n_kv_heads, int pos){
    rope_base(q, k, head_dim, n_heads, n_kv_heads, pos, 10000.0f);
}

void rope_base(float* q, float* k, int head_dim, int n_heads, int n_kv_heads, int pos, float base){
    // Apply rotation over head_dim/2 pairs
    #pragma omp parallel for schedule(static)
    for (int h = 0; h < n_heads; h++) {
        float* qh = q + h * head_dim;
        for (int i = 0; i < head_dim / 2; i++) {
            float freq  = 1.0f / powf(base, (float)(2 * i) / (float)head_dim);
            float theta = (float)pos * freq;
            float cos_t = cosf(theta);
            float sin_t = sinf(theta);

            float q0 = qh[2 * i];
            float q1 = qh[2 * i + 1];
            qh[2 * i]     = q0 * cos_t - q1 * sin_t;
            qh[2 * i + 1] = q0 * sin_t + q1 * cos_t;
        }
    }

    #pragma omp parallel for schedule(static)
    for (int h = 0; h < n_kv_heads; h++) {
        float* kh = k + h * head_dim;
        for (int i = 0; i < head_dim / 2; i++) {
            float freq  = 1.0f / powf(base, (float)(2 * i) / (float)head_dim);
            float theta = (float)pos * freq;
            float cos_t = cosf(theta);
            float sin_t = sinf(theta);

            float k0 = kh[2 * i];
            float k1 = kh[2 * i + 1];
            kh[2 * i]     = k0 * cos_t - k1 * sin_t;
            kh[2 * i + 1] = k0 * sin_t + k1 * cos_t;
        }
    }
}

// Per-channel depthwise causal conv1d.
//
// GGUF stores the conv kernel with shape=[l_cache, dim] where dim[0]=l_cache is the
// innermost (contiguous) axis. In C terms the layout is weight[c * l_cache + k]:
// per-channel, each channel's l_cache taps are contiguous.
//
// state is laid out time-major: state[k * dim + c], where k=0 is the oldest timestep
// and k=l_cache-1 is the current one (newest appended at index l_cache-1).
// Consequently weight[c][l_cache-1] is applied to the current input, matching the
// standard causal conv1d convention.
void causal_conv1d(float* out, const float* state, const float* weight, int l_cache, int dim){
    #pragma omp parallel for schedule(static)
    for (int c = 0; c < dim; c++) {
        float acc = 0.0f;
        for (int k = 0; k < l_cache; k++) {
            acc += weight[c * l_cache + k] * state[k * dim + c];
        }
        out[c] = acc;
    }
}

void softmax(float* x, int size){
    float max_val = -INFINITY;
    for(int i = 0 ; i < size ; i++){
        if(x[i] > max_val) max_val = x[i];
    }

    float sum = 0.0f;
    for(int i = 0 ; i < size ; i++){
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }

    for(int i = 0 ; i < size ; i++){
        x[i] /= sum;
    }
}

void silu(float* out, const float* gate, const float* up, int size){
    #pragma omp parallel for schedule(static)

    for (int i = 0; i < size; i++) {
        float s = 1.0f / (1.0f + expf(-gate[i]));  // sigmoid
        out[i] = gate[i] * s * up[i];
    }
}