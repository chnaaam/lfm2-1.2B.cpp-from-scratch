#include "./model.h"
#include "./dequantize.h"
#include "./ops.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// ----------------------------------------------------------------
// Default max sequence length used for KV/conv caches.
// LFM2's advertised context length is very large (128k); allocating a KV cache
// that wide up-front is prohibitive, so we cap it here.
// ----------------------------------------------------------------
#define MODEL_DEFAULT_MAX_SEQ_LEN 2048

// ----------------------------------------------------------------
// Metadata helpers
// ----------------------------------------------------------------

static uint32_t meta_u32(GGUFContext* ctx, const char* key, uint32_t def){
    GGUFMetadataKV* kv = gguf_find_metadata_kv(ctx, key);
    return kv ? kv->value.u32 : def;
}

static float meta_f32(GGUFContext* ctx, const char* key, float def){
    GGUFMetadataKV* kv = gguf_find_metadata_kv(ctx, key);
    return kv ? kv->value.f32 : def;
}

// ----------------------------------------------------------------
// Tensor loaders
// ----------------------------------------------------------------

// Dequantize a tensor (of any supported type) into a freshly malloc'd float buffer.
// Returns NULL if the tensor is missing or the type is unsupported.
static float* load_f32(GGUFContext* ctx, const char* name){
    int64_t idx = gguf_find_tensor(ctx, name);
    if (idx < 0) {
        fprintf(stderr, "Error: tensor not found: %s\n", name);
        return NULL;
    }

    GGUFTensorInfo* t = &ctx->tensors[idx];
    uint64_t n = gguf_tensor_numel(t);

    float* buf = (float*)malloc(n * sizeof(float));
    if (!buf) return NULL;

    void* raw = gguf_get_tensor_data(ctx, (uint64_t)idx);
    if (!raw) { free(buf); return NULL; }

    switch (t->type) {
        case GGML_TYPE_F32:
            memcpy(buf, raw, n * sizeof(float));
            break;
        case GGML_TYPE_Q8_0:
            dequantize_Q8_0(raw, buf, n);
            break;
        case GGML_TYPE_Q4_K:
            dequantize_Q4_K(raw, buf, n);
            break;
        default:
            fprintf(stderr, "Error: unsupported dequant type %d for '%s'\n", t->type, name);
            free(buf);
            return NULL;
    }
    return buf;
}

static float* try_load_f32(GGUFContext* ctx, const char* name){
    if (gguf_find_tensor(ctx, name) < 0) return NULL;
    return load_f32(ctx, name);
}

// Load a quant tensor by pointing at the mmap region directly (no copy/conversion).
// `silent`: when true, missing tensors do not log an error (used for optional lookups
// such as weight-tied lm_head).
static int load_quant_opt(GGUFContext* ctx, const char* name, GGUFQuantTensor* out, int silent){
    int64_t idx = gguf_find_tensor(ctx, name);
    if (idx < 0) {
        if (!silent) fprintf(stderr, "Error: tensor not found: %s\n", name);
        return -1;
    }

    GGUFTensorInfo* t = &ctx->tensors[idx];
    out->type = t->type;
    out->data = gguf_get_tensor_data(ctx, (uint64_t)idx);
    out->n_cols = t->n_dimensions > 0 ? (int)t->dimensions[0] : 0;
    out->n_rows = t->n_dimensions > 1 ? (int)t->dimensions[1] : 1;
    return out->data ? 0 : -1;
}

static int load_quant(GGUFContext* ctx, const char* name, GGUFQuantTensor* out){
    return load_quant_opt(ctx, name, out, 0);
}

// ----------------------------------------------------------------
// Layer-kind detection
// ----------------------------------------------------------------
// Prefer `lfm2.attention.head_count_kv` (array<i32>): entry == 0 means
// the layer is a short-conv layer, non-zero means attention (with that
// many GQA KV heads). Falls back to tensor-name probing if the metadata
// array isn't present.
static void detect_layer_kinds(GGUFContext* ctx, ModelConfig* cfg){
    cfg->layer_kind = (LayerKind*)calloc(cfg->n_layers, sizeof(LayerKind));

    GGUFMetadataKV* kv = gguf_find_metadata_kv(ctx, "lfm2.attention.head_count_kv");
    if (kv && kv->value_type == GGUF_TYPE_ARRAY &&
        kv->value.array.count == cfg->n_layers) {
        uint32_t n_kv_max = 0;
        for (uint32_t l = 0; l < cfg->n_layers; l++) {
            int32_t nkv = kv->value.array.values[l].i32;
            cfg->layer_kind[l] = (nkv == 0) ? LAYER_SHORTCONV : LAYER_ATTENTION;
            if (nkv > (int32_t)n_kv_max) n_kv_max = (uint32_t)nkv;
        }
        if (n_kv_max) cfg->n_kv_heads = n_kv_max;
        return;
    }

    // Fallback: probe tensor names.
    char buf[128];
    for (uint32_t l = 0; l < cfg->n_layers; l++) {
        snprintf(buf, sizeof(buf), "blk.%u.attn_q.weight", l);
        cfg->layer_kind[l] = (gguf_find_tensor(ctx, buf) >= 0)
            ? LAYER_ATTENTION : LAYER_SHORTCONV;
    }
}

// ----------------------------------------------------------------
// model_init
// ----------------------------------------------------------------

int model_init(Model* m, GGUFContext* ctx){
    memset(m, 0, sizeof(Model));
    ModelConfig*  config  = &m->config;
    ModelWeights* weights = &m->weights;

    // 1. config
    config->n_layers    = meta_u32(ctx, "lfm2.block_count",             16);
    config->n_heads     = meta_u32(ctx, "lfm2.attention.head_count",    32);
    config->dim         = meta_u32(ctx, "lfm2.embedding_length",        2048);
    config->ffn_dim     = meta_u32(ctx, "lfm2.feed_forward_length",     8192);
    config->vocab_size  = meta_u32(ctx, "lfm2.vocab_size",              65536);
    config->l_cache     = meta_u32(ctx, "lfm2.shortconv.l_cache",       3);
    config->rms_eps     = meta_f32(ctx, "lfm2.attention.layer_norm_rms_epsilon", 1e-5f);
    config->rope_base   = meta_f32(ctx, "lfm2.rope.freq_base",          1000000.0f);
    config->head_dim    = config->dim / config->n_heads;
    config->n_kv_heads  = config->n_heads;      // will be overwritten by detect_layer_kinds
    config->max_seq_len = MODEL_DEFAULT_MAX_SEQ_LEN;

    // 2. per-layer kind
    detect_layer_kinds(ctx, config);

    // 3. top-level weights
    weights->token_embd      = load_f32(ctx, "token_embd.weight");
    weights->token_embd_norm = load_f32(ctx, "token_embd_norm.weight");
    weights->output_norm     = try_load_f32(ctx, "output_norm.weight");

    if (!weights->token_embd || !weights->token_embd_norm) {
        fprintf(stderr, "Error: required embedding tensors missing\n");
        return -1;
    }

    // LFM2 GGUFs ship without a separate lm_head; fall back to weight tying.
    if (load_quant_opt(ctx, "output.weight", &weights->output, 1) != 0) {
        weights->output.type   = GGML_TYPE_F32;
        weights->output.data   = weights->token_embd;
        weights->output.n_cols = (int)config->dim;
        weights->output.n_rows = (int)config->vocab_size;
    }

    if (!weights->output_norm) {
        // LFM2 ships `token_embd_norm.weight` as its FINAL hidden-state norm
        // (transformers calls this `embedding_norm` and applies it after the last
        // block, not after the embedding lookup). When `output_norm.weight` is
        // absent we therefore alias it to `token_embd_norm` and apply it only at
        // the end of the forward pass — never on the input embedding itself.
        weights->output_norm = weights->token_embd_norm;
    }

    // 4. per-layer weights
    weights->layers = (LayerWeights*)calloc(config->n_layers, sizeof(LayerWeights));
    if (!weights->layers) return -1;

    char name[128];
    for (uint32_t l = 0; l < config->n_layers; l++) {
        LayerWeights* lw = &weights->layers[l];
        lw->kind = config->layer_kind[l];

        snprintf(name, sizeof(name), "blk.%u.attn_norm.weight", l);
        lw->attn_norm = load_f32(ctx, name);
        if (!lw->attn_norm) return -1;

        if (lw->kind == LAYER_ATTENTION) {
            AttnBlock* ab = &lw->op.attn;

            snprintf(name, sizeof(name), "blk.%u.attn_q.weight",      l);
            if (load_quant(ctx, name, &ab->q) != 0) return -1;
            snprintf(name, sizeof(name), "blk.%u.attn_k.weight",      l);
            if (load_quant(ctx, name, &ab->k) != 0) return -1;
            snprintf(name, sizeof(name), "blk.%u.attn_v.weight",      l);
            if (load_quant(ctx, name, &ab->v) != 0) return -1;
            snprintf(name, sizeof(name), "blk.%u.attn_output.weight", l);
            if (load_quant(ctx, name, &ab->attn_out) != 0) return -1;

            // QK-norm weights are per-head (shape [head_dim])
            snprintf(name, sizeof(name), "blk.%u.attn_q_norm.weight", l);
            ab->attn_q_norm = try_load_f32(ctx, name);
            snprintf(name, sizeof(name), "blk.%u.attn_k_norm.weight", l);
            ab->attn_k_norm = try_load_f32(ctx, name);
        } else {
            ConvBlock* cb = &lw->op.conv;

            snprintf(name, sizeof(name), "blk.%u.shortconv.in_proj.weight", l);
            if (load_quant(ctx, name, &cb->in_proj) != 0) return -1;
            snprintf(name, sizeof(name), "blk.%u.shortconv.out_proj.weight", l);
            if (load_quant(ctx, name, &cb->out_proj) != 0) return -1;
            snprintf(name, sizeof(name), "blk.%u.shortconv.conv.weight", l);
            cb->conv_w = load_f32(ctx, name);
            if (!cb->conv_w) return -1;
        }

        // FFN (common to both block kinds)
        snprintf(name, sizeof(name), "blk.%u.ffn_norm.weight", l);
        lw->ffn_norm = load_f32(ctx, name);
        if (!lw->ffn_norm) return -1;

        snprintf(name, sizeof(name), "blk.%u.ffn_gate.weight", l);
        if (load_quant(ctx, name, &lw->ffn_gate) != 0) return -1;
        snprintf(name, sizeof(name), "blk.%u.ffn_up.weight",   l);
        if (load_quant(ctx, name, &lw->ffn_up)   != 0) return -1;
        snprintf(name, sizeof(name), "blk.%u.ffn_down.weight", l);
        if (load_quant(ctx, name, &lw->ffn_down) != 0) return -1;

        printf("  loaded layer %u/%u (%s)\r", l + 1, config->n_layers,
               lw->kind == LAYER_ATTENTION ? "attn" : "conv");
        fflush(stdout);
    }
    printf("\n");

    // 5. KV cache (allocated for every layer, but only attention layers use their slot)
    uint64_t kv_elems = (uint64_t)config->n_layers
                       * config->max_seq_len
                       * config->n_kv_heads
                       * config->head_dim;
    m->kv.k = (float*)calloc(kv_elems, sizeof(float));
    m->kv.v = (float*)calloc(kv_elems, sizeof(float));
    if (!m->kv.k || !m->kv.v) return -1;

    // 6. conv cache (per-layer l_cache * dim, used by shortconv layers)
    uint64_t conv_elems = (uint64_t)config->n_layers * config->l_cache * config->dim;
    m->conv_cache.state = (float*)calloc(conv_elems, sizeof(float));
    if (!m->conv_cache.state) return -1;

    // 7. compute scratch buffers
    RunBuffer* buf = &m->buf;
    uint32_t d = config->dim;
    uint32_t hd = config->head_dim;
    buf->x        = (float*)malloc(d                                      * sizeof(float));
    buf->xb       = (float*)malloc(d                                      * sizeof(float));
    buf->q        = (float*)malloc(config->n_heads    * hd                * sizeof(float));
    buf->k        = (float*)malloc(config->n_kv_heads * hd                * sizeof(float));
    buf->v        = (float*)malloc(config->n_kv_heads * hd                * sizeof(float));
    buf->attn     = (float*)malloc(config->n_heads    * config->max_seq_len * sizeof(float));
    buf->attn_out = (float*)malloc(d                                      * sizeof(float));
    buf->gate     = (float*)malloc(config->ffn_dim                        * sizeof(float));
    buf->up       = (float*)malloc(config->ffn_dim                        * sizeof(float));
    buf->ffn_out  = (float*)malloc(config->ffn_dim                        * sizeof(float));
    buf->logits   = (float*)malloc(config->vocab_size                     * sizeof(float));
    buf->conv_BCx = (float*)malloc(3 * d                                  * sizeof(float));
    buf->conv_Bx  = (float*)malloc(d                                      * sizeof(float));
    buf->conv_y   = (float*)malloc(d                                      * sizeof(float));

    if (!buf->x || !buf->xb || !buf->q || !buf->k || !buf->v ||
        !buf->attn || !buf->attn_out || !buf->gate || !buf->up ||
        !buf->ffn_out || !buf->logits ||
        !buf->conv_BCx || !buf->conv_Bx || !buf->conv_y) return -1;

    printf("----- model initialized -----\n");
    return 0;
}

// ----------------------------------------------------------------
// model_free
// ----------------------------------------------------------------

void model_free(Model* m){
    ModelConfig*  config  = &m->config;
    ModelWeights* w       = &m->weights;

    free(w->token_embd);
    // output_norm may alias token_embd_norm; only free the original
    if (w->output_norm != w->token_embd_norm) free(w->output_norm);
    free(w->token_embd_norm);

    if (w->layers) {
        for (uint32_t l = 0; l < config->n_layers; l++) {
            LayerWeights* lw = &w->layers[l];
            free(lw->attn_norm);
            free(lw->ffn_norm);
            if (lw->kind == LAYER_ATTENTION) {
                free(lw->op.attn.attn_q_norm);
                free(lw->op.attn.attn_k_norm);
                // quant tensors are mmap pointers, no free
            } else {
                free(lw->op.conv.conv_w);
            }
        }
        free(w->layers);
    }

    free(config->layer_kind);

    free(m->kv.k);
    free(m->kv.v);
    free(m->conv_cache.state);

    RunBuffer* b = &m->buf;
    free(b->x);    free(b->xb);
    free(b->q);    free(b->k);    free(b->v);
    free(b->attn); free(b->attn_out);
    free(b->gate); free(b->up);   free(b->ffn_out);
    free(b->logits);
    free(b->conv_BCx); free(b->conv_Bx); free(b->conv_y);

    memset(m, 0, sizeof(Model));
}

// ----------------------------------------------------------------
// Per-layer forward helpers
// ----------------------------------------------------------------

static void forward_attention(Model* m, LayerWeights* lw, uint32_t layer_idx, uint32_t pos){
    ModelConfig* config = &m->config;
    RunBuffer*   buf    = &m->buf;
    AttnBlock*   ab     = &lw->op.attn;

    uint32_t hd        = config->head_dim;
    uint32_t kv_stride = config->n_kv_heads * hd;       // stride per timestep in KV cache
    float    scale     = 1.0f / sqrtf((float)hd);

    // Pre-norm
    rmsnorm_eps(buf->xb, buf->x, lw->attn_norm, (int)config->dim, config->rms_eps);

    // Q, K, V projections
    matmul(buf->q, buf->xb, &ab->q, (int)config->dim, (int)(config->n_heads    * hd));
    matmul(buf->k, buf->xb, &ab->k, (int)config->dim, (int)(config->n_kv_heads * hd));
    matmul(buf->v, buf->xb, &ab->v, (int)config->dim, (int)(config->n_kv_heads * hd));

    // Per-head QK-norm
    if (ab->attn_q_norm) {
        for (uint32_t h = 0; h < config->n_heads; h++) {
            float* qh = buf->q + h * hd;
            rmsnorm_eps(qh, qh, ab->attn_q_norm, (int)hd, config->rms_eps);
        }
    }
    if (ab->attn_k_norm) {
        for (uint32_t h = 0; h < config->n_kv_heads; h++) {
            float* kh = buf->k + h * hd;
            rmsnorm_eps(kh, kh, ab->attn_k_norm, (int)hd, config->rms_eps);
        }
    }

    // RoPE
    rope_base(buf->q, buf->k, (int)hd,
              (int)config->n_heads, (int)config->n_kv_heads,
              (int)pos, config->rope_base);

    // Write current K, V into the cache
    float* k_cache = m->kv.k + ((size_t)layer_idx * config->max_seq_len + pos) * kv_stride;
    float* v_cache = m->kv.v + ((size_t)layer_idx * config->max_seq_len + pos) * kv_stride;
    memcpy(k_cache, buf->k, kv_stride * sizeof(float));
    memcpy(v_cache, buf->v, kv_stride * sizeof(float));

    // Multi-head attention
    #pragma omp parallel for schedule(static)
    for (uint32_t h = 0; h < config->n_heads; h++) {
        float*   qh    = buf->q    + h * hd;
        float*   attn  = buf->attn + h * config->max_seq_len;
        uint32_t kv_h  = h / (config->n_heads / config->n_kv_heads);

        for (uint32_t t = 0; t <= pos; t++) {
            float* kt = m->kv.k + ((size_t)layer_idx * config->max_seq_len + t) * kv_stride
                       + kv_h * hd;
            float score = 0.0f;
            for (uint32_t d = 0; d < hd; d++) score += qh[d] * kt[d];
            attn[t] = score * scale;
        }

        softmax(attn, (int)pos + 1);

        float* oh = buf->attn_out + h * hd;
        for (uint32_t d = 0; d < hd; d++) oh[d] = 0.0f;
        for (uint32_t t = 0; t <= pos; t++) {
            float* vt = m->kv.v + ((size_t)layer_idx * config->max_seq_len + t) * kv_stride
                       + kv_h * hd;
            for (uint32_t d = 0; d < hd; d++) oh[d] += attn[t] * vt[d];
        }
    }

    // Output projection + residual
    matmul(buf->xb, buf->attn_out, &ab->attn_out,
           (int)(config->n_heads * hd), (int)config->dim);
    for (uint32_t i = 0; i < config->dim; i++) buf->x[i] += buf->xb[i];
}

static void forward_shortconv(Model* m, LayerWeights* lw, uint32_t layer_idx){
    ModelConfig* config = &m->config;
    RunBuffer*   buf    = &m->buf;
    ConvBlock*   cb     = &lw->op.conv;

    uint32_t d       = config->dim;
    uint32_t l_cache = config->l_cache;

    // Pre-norm
    rmsnorm_eps(buf->xb, buf->x, lw->attn_norm, (int)d, config->rms_eps);

    // in_proj: dim -> 3*dim (packed as [B, C, x])
    matmul(buf->conv_BCx, buf->xb, &cb->in_proj, (int)d, (int)(3 * d));

    const float* B  = buf->conv_BCx;
    const float* C  = buf->conv_BCx + d;
    const float* xv = buf->conv_BCx + 2 * d;

    // Element-wise gating B * x
    for (uint32_t i = 0; i < d; i++) buf->conv_Bx[i] = B[i] * xv[i];

    // Shift conv state one step older, then append the new sample at the
    // newest slot (index l_cache-1). Layout: state[k * d + c].
    float* state = m->conv_cache.state + (size_t)layer_idx * l_cache * d;
    if (l_cache > 1) {
        memmove(state,
                state + d,
                (size_t)(l_cache - 1) * d * sizeof(float));
    }
    memcpy(state + (size_t)(l_cache - 1) * d,
           buf->conv_Bx,
           (size_t)d * sizeof(float));

    // Per-channel depthwise causal conv
    causal_conv1d(buf->conv_y, state, cb->conv_w, (int)l_cache, (int)d);

    // Element-wise C * conv_out, in place in conv_y
    for (uint32_t i = 0; i < d; i++) buf->conv_y[i] *= C[i];

    // out_proj + residual
    matmul(buf->xb, buf->conv_y, &cb->out_proj, (int)d, (int)d);
    for (uint32_t i = 0; i < d; i++) buf->x[i] += buf->xb[i];
}

static void forward_ffn(Model* m, LayerWeights* lw){
    ModelConfig* config = &m->config;
    RunBuffer*   buf    = &m->buf;

    rmsnorm_eps(buf->xb, buf->x, lw->ffn_norm, (int)config->dim, config->rms_eps);

    matmul(buf->gate, buf->xb, &lw->ffn_gate, (int)config->dim, (int)config->ffn_dim);
    matmul(buf->up,   buf->xb, &lw->ffn_up,   (int)config->dim, (int)config->ffn_dim);

    silu(buf->ffn_out, buf->gate, buf->up, (int)config->ffn_dim);

    matmul(buf->xb, buf->ffn_out, &lw->ffn_down, (int)config->ffn_dim, (int)config->dim);
    for (uint32_t i = 0; i < config->dim; i++) buf->x[i] += buf->xb[i];
}

// ----------------------------------------------------------------
// forward
// ----------------------------------------------------------------

float* forward(Model* m, uint32_t token, uint32_t pos){
    ModelConfig*  config  = &m->config;
    ModelWeights* weights = &m->weights;
    RunBuffer*    buf     = &m->buf;

    // 1. Embedding lookup
    memcpy(buf->x,
           weights->token_embd + (size_t)token * config->dim,
           config->dim * sizeof(float));

    // 2. (LFM2 has no input embedding norm. The tensor named `token_embd_norm`
    //     in the GGUF is actually the final hidden-state norm — see model_init.)

    // 3. Block loop
    for (uint32_t l = 0; l < config->n_layers; l++) {
        LayerWeights* lw = &weights->layers[l];

        if (lw->kind == LAYER_ATTENTION) {
            forward_attention(m, lw, l, pos);
        } else {
            forward_shortconv(m, lw, l);
        }

        forward_ffn(m, lw);
    }

    // 4. Final norm + lm_head
    rmsnorm_eps(buf->xb, buf->x, weights->output_norm,
                (int)config->dim, config->rms_eps);
    matmul(buf->logits, buf->xb, &weights->output,
           (int)config->dim, (int)config->vocab_size);

    return buf->logits;
}
