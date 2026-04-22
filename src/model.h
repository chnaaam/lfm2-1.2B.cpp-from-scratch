#ifndef MODEL_H
#define MODEL_H

#include <stdint.h>
#include "./gguf.h"

// ------------------------------------------------------------
// Layer kind (LFM2 is a hybrid of attention and short-conv layers)
// ------------------------------------------------------------

typedef enum {
    LAYER_SHORTCONV = 0,
    LAYER_ATTENTION = 1,
} LayerKind;

// ------------------------------------------------------------
// Model Config
// ------------------------------------------------------------

typedef struct {
    uint32_t n_layers;              // total blocks (lfm2.block_count)
    uint32_t n_heads;               // attention heads
    uint32_t n_kv_heads;            // GQA kv heads for attention layers (max over layers, typically 8)
    uint32_t head_dim;              // dim per head (= dim / n_heads)
    uint32_t dim;                   // embedding dim
    uint32_t ffn_dim;               // feed-forward dim
    uint32_t vocab_size;
    uint32_t max_seq_len;
    uint32_t l_cache;               // shortconv kernel size
    float    rms_eps;               // layer norm rms epsilon
    float    rope_base;             // RoPE theta
    LayerKind* layer_kind;          // [n_layers] - per-layer kind
} ModelConfig;

// ----------------------------------------------------------------
// Layer weights (mmap pointers, no copy)
// ----------------------------------------------------------------

typedef struct {
    // QK-norm applied per-head (shape [head_dim])
    float*          attn_q_norm;
    float*          attn_k_norm;

    GGUFQuantTensor q;              // (n_heads * head_dim, dim)
    GGUFQuantTensor k;              // (n_kv_heads * head_dim, dim)
    GGUFQuantTensor v;              // (n_kv_heads * head_dim, dim)
    GGUFQuantTensor attn_out;       // (dim, n_heads * head_dim)
} AttnBlock;

typedef struct {
    GGUFQuantTensor in_proj;        // (3*dim, dim)  packed: [B, C, x]
    float*          conv_w;         // (l_cache, dim) depthwise conv weights, F32
    GGUFQuantTensor out_proj;       // (dim, dim)
} ConvBlock;

typedef struct {
    LayerKind kind;

    // Pre-op norm (used by both attention and short-conv blocks)
    float*          attn_norm;

    union {
        AttnBlock attn;
        ConvBlock conv;
    } op;

    // FFN: same structure for both block kinds
    float*          ffn_norm;
    GGUFQuantTensor ffn_gate;       // (ffn_dim, dim)
    GGUFQuantTensor ffn_up;         // (ffn_dim, dim)
    GGUFQuantTensor ffn_down;       // (dim, ffn_dim)
} LayerWeights;

// ----------------------------------------------------------------
// Full model weights
// ----------------------------------------------------------------

typedef struct {
    float*          token_embd;     // (vocab_size, dim)  F32 dequantized
    float*          token_embd_norm;// (dim,)
    LayerWeights*   layers;         // [n_layers]
    float*          output_norm;    // (dim,)
    GGUFQuantTensor output;         // (vocab_size, dim)  lm_head (weight-tied w/ token_embd if missing)
} ModelWeights;

// ----------------------------------------------------------------
// KV Cache (used by attention layers only; shortconv layers leave their slots unused)
// ----------------------------------------------------------------

typedef struct {
    float* k;   // (n_layers, max_seq_len, n_kv_heads, head_dim)
    float* v;   // (n_layers, max_seq_len, n_kv_heads, head_dim)
} KVCache;

// ----------------------------------------------------------------
// Convolution state cache (used by shortconv layers)
// Stores the most recent (l_cache) timesteps of the Bx signal per layer.
// state[l][0] = most recent, state[l][l_cache-1] = oldest
// ----------------------------------------------------------------

typedef struct {
    float* state;  // (n_layers, l_cache, dim)
} ConvCache;

// ----------------------------------------------------------------
// Run buffers (reused each step)
// ----------------------------------------------------------------

typedef struct {
    float* x;        // (dim,) current hidden state
    float* xb;       // (dim,) post-norm buffer
    float* q;        // (n_heads * head_dim,)
    float* k;        // (n_kv_heads * head_dim,)
    float* v;        // (n_kv_heads * head_dim,)
    float* attn;     // (n_heads, max_seq_len) attention scores
    float* attn_out; // (dim,)
    float* gate;     // (ffn_dim,)
    float* up;       // (ffn_dim,)
    float* ffn_out;  // (ffn_dim,)
    float* logits;   // (vocab_size,)

    // shortconv scratch
    float* conv_BCx; // (3*dim,) result of in_proj
    float* conv_Bx;  // (dim,)   elementwise B * x
    float* conv_y;   // (dim,)   conv output times C (pre out_proj)
} RunBuffer;

// ----------------------------------------------------------------
// Full model
// ----------------------------------------------------------------

typedef struct {
    ModelConfig  config;
    ModelWeights weights;
    KVCache      kv;
    ConvCache    conv_cache;
    RunBuffer    buf;
} Model;

// ----------------------------------------------------------------
int model_init(Model* m, GGUFContext* ctx);
void model_free(Model* m);

float* forward(Model* m, uint32_t token, uint32_t pos);

#endif
