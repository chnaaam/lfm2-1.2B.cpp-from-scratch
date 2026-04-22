#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/gguf.h"

static const char* ggml_type_str(int type){
    switch (type) {
        case GGML_TYPE_F32:     return "F32";
        case GGML_TYPE_F16:     return "F16";
        case GGML_TYPE_Q4_0:    return "Q4_0";
        case GGML_TYPE_Q4_1:    return "Q4_1";
        case GGML_TYPE_Q5_0:    return "Q5_0";
        case GGML_TYPE_Q5_1:    return "Q5_1";
        case GGML_TYPE_Q8_0:    return "Q8_0";
        case GGML_TYPE_Q8_1:    return "Q8_1";
        case GGML_TYPE_Q2_K:    return "Q2_K";
        case GGML_TYPE_Q3_K:    return "Q3_K";
        case GGML_TYPE_Q4_K:    return "Q4_K";
        case GGML_TYPE_Q5_K:    return "Q5_K";
        case GGML_TYPE_Q6_K:    return "Q6_K";
        case GGML_TYPE_Q8_K:    return "Q8_K";
        case GGML_TYPE_BF16:    return "BF16";
        default:                return "?";
    }
}

static const char* value_type_str(GGUFValueType t){
    switch (t) {
        case GGUF_TYPE_UINT8:   return "u8";
        case GGUF_TYPE_INT8:    return "i8";
        case GGUF_TYPE_UINT16:  return "u16";
        case GGUF_TYPE_INT16:   return "i16";
        case GGUF_TYPE_UINT32:  return "u32";
        case GGUF_TYPE_INT32:   return "i32";
        case GGUF_TYPE_FLOAT32: return "f32";
        case GGUF_TYPE_BOOL:    return "bool";
        case GGUF_TYPE_STRING:  return "string";
        case GGUF_TYPE_ARRAY:   return "array";
        case GGUF_TYPE_UINT64:  return "u64";
        case GGUF_TYPE_INT64:   return "i64";
        case GGUF_TYPE_FLOAT64: return "f64";
        default:                return "?";
    }
}

static void print_scalar(GGUFValueType t, const GGUFValue* v){
    switch (t) {
        case GGUF_TYPE_UINT8:   printf("%u",  v->u8); break;
        case GGUF_TYPE_INT8:    printf("%d",  v->i8); break;
        case GGUF_TYPE_UINT16:  printf("%u",  v->u16); break;
        case GGUF_TYPE_INT16:   printf("%d",  v->i16); break;
        case GGUF_TYPE_UINT32:  printf("%u",  v->u32); break;
        case GGUF_TYPE_INT32:   printf("%d",  v->i32); break;
        case GGUF_TYPE_FLOAT32: printf("%g",  v->f32); break;
        case GGUF_TYPE_BOOL:    printf("%s",  v->bool_ ? "true" : "false"); break;
        case GGUF_TYPE_UINT64:  printf("%llu", (unsigned long long)v->u64); break;
        case GGUF_TYPE_INT64:   printf("%lld", (long long)v->i64); break;
        case GGUF_TYPE_FLOAT64: printf("%g",  v->f64); break;
        case GGUF_TYPE_STRING:
            if (v->string.len > 64) {
                printf("\"%.64s...\"(len=%llu)",
                       v->string.data, (unsigned long long)v->string.len);
            } else {
                printf("\"%s\"", v->string.data);
            }
            break;
        default:                printf("?"); break;
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr,
            "Usage: %s <model.gguf>\n",
            argv[0]);
        return 1;
    }

    const char* model_path  = argv[1];

    // 1. Load GGUF (header + metadata + tensor info)
    GGUFContext ctx = {0};
    if (gguf_open(&ctx, model_path) != 0) return 1;

    // 2. mmap tensor data region
    if (gguf_mmap(&ctx) != 0) return 1;

    // 3. Dump metadata KVs
    printf("\n===== Metadata (%llu entries) =====\n",
           (unsigned long long)ctx.metadata_kv_count);
    for (uint64_t i = 0; i < ctx.metadata_kv_count; i++) {
        GGUFMetadataKV* kv = &ctx.metadata[i];
        printf("  [%-6s] %s = ", value_type_str(kv->value_type), kv->key.data);
        if (kv->value_type == GGUF_TYPE_ARRAY) {
            printf("array<%s>(count=%llu) [",
                   value_type_str(kv->value.array.type),
                   (unsigned long long)kv->value.array.count);
            uint64_t preview = kv->value.array.count < 6 ? kv->value.array.count : 6;
            for (uint64_t j = 0; j < preview; j++) {
                if (j) printf(", ");
                print_scalar(kv->value.array.type, &kv->value.array.values[j]);
            }
            if (kv->value.array.count > preview) printf(", ...");
            printf("]");
        } else {
            print_scalar(kv->value_type, &kv->value);
        }
        printf("\n");
    }

    // 4. Dump tensor info
    printf("\n===== Tensors (%llu entries) =====\n",
           (unsigned long long)ctx.tensor_count);
    for (uint64_t i = 0; i < ctx.tensor_count; i++) {
        GGUFTensorInfo* t = &ctx.tensors[i];
        printf("  [%-4s] %-60s shape=[", ggml_type_str(t->type), t->name);
        for (int d = 0; d < t->n_dimensions; d++) {
            if (d) printf(", ");
            printf("%llu", (unsigned long long)t->dimensions[d]);
        }
        printf("] numel=%llu offset=%llu\n",
               (unsigned long long)gguf_tensor_numel(t),
               (unsigned long long)t->offset);
    }

    // 5. clean up
    gguf_close(&ctx);
    return 0;
}
