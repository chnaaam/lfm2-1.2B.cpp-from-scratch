/*
GGUF Format Specification:
Header:
- GGUF Magic Number     (4bytes): 0x47475546 (ASCII: GGuf)
- Version               (4bytes): current version : 3
- Tensor count          (8bytes, UINT64): number of tensors
- metadata_kv_count     (8bytes, UINT64): number of metadata key-value pairs
- metadata_kv_pairs     (variable): key-value pairs
- tensors info with tensor_count values:
    name                (GGUF) string
    n_dimensions        (UINT32)
    dimensions          (UINT64[])
    type:               (UINT32)
    offset:             (UINT64)

Rest of the file:
- data for each tensor
*/

#ifndef GGUF_H
#define GGUF_H

#include <stdio.h>
#include <stdint.h>

// ── types ──────────────────────────────────────────
typedef struct {
    uint64_t len;
    char*    data;  // null-terminated string
} GGUFString;

typedef enum {
    GGML_TYPE_F32     = 0,
    GGML_TYPE_F16     = 1,
    GGML_TYPE_Q4_0    = 2,
    GGML_TYPE_Q4_1    = 3,
    // 4, 5 는 legacy — 미사용
    GGML_TYPE_Q5_0    = 6,
    GGML_TYPE_Q5_1    = 7,
    GGML_TYPE_Q8_0    = 8,
    GGML_TYPE_Q8_1    = 9,
    GGML_TYPE_Q2_K    = 10,
    GGML_TYPE_Q3_K    = 11,
    GGML_TYPE_Q4_K    = 12,
    GGML_TYPE_Q5_K    = 13,
    GGML_TYPE_Q6_K    = 14,
    GGML_TYPE_Q8_K    = 15,
    GGML_TYPE_IQ2_XXS = 16,
    GGML_TYPE_IQ2_XS  = 17,
    GGML_TYPE_IQ3_XXS = 18,
    GGML_TYPE_IQ1_S   = 19,
    GGML_TYPE_IQ4_NL  = 20,
    GGML_TYPE_IQ3_S   = 21,
    GGML_TYPE_IQ2_S   = 22,
    GGML_TYPE_IQ4_XS  = 23,
    GGML_TYPE_I8      = 24,
    GGML_TYPE_I16     = 25,
    GGML_TYPE_I32     = 26,
    GGML_TYPE_I64     = 27,
    GGML_TYPE_F64     = 28,
    GGML_TYPE_IQ1_M   = 29,
    GGML_TYPE_BF16    = 30,
} GGMLType;

typedef enum {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
} GGUFValueType;

typedef struct GGUFValue GGUFValue;

typedef struct {
    GGUFValueType type;
    uint64_t      count;
    GGUFValue*    values;
} GGUFArray;

struct GGUFValue {
    union {
        uint8_t   u8;
        int8_t    i8;
        uint16_t  u16;
        int16_t   i16;
        uint32_t  u32;
        int32_t   i32;
        float     f32;
        uint64_t  u64;
        int64_t   i64;
        double    f64;
        uint8_t   bool_;
        GGUFString string;
        GGUFArray  array;
    };
};

typedef struct {
    GGUFString key;
    GGUFValueType value_type;
    GGUFValue value;
} GGUFMetadataKV;

typedef struct {
    GGMLType type;
    void*    data;    // raw mmap 포인터
    int      n_rows;
    int      n_cols;  // = in_dim (항상 32의 배수)
} GGUFQuantTensor;

typedef struct {
    char* name;             // name of the tensor
    int n_dimensions;       // number of dimensions
    uint64_t* dimensions;   // dimensions of the tensor
    int type;               // type of the tensor
    uint64_t offset;        // offset of the tensor in the file
} GGUFTensorInfo;

typedef struct {
    void*    data;          // Entire file mapped in memory
    size_t   size;          // File size
    size_t   data_offset;   // Start of tensor data section (file-based)
} GGUFMmap;

typedef struct {
    FILE* file;
    uint32_t version;           // GGUF version
    uint64_t tensor_count;      // number of tensors
    uint64_t metadata_kv_count; // number of metadata key-value pairs
    GGUFMetadataKV* metadata;   // metadata key-value pairs
    GGUFTensorInfo* tensors;     // tensor information
    GGUFMmap         mmap;      // mmap information
} GGUFContext;

// ── functions ──────────────────────────────────────────
int     gguf_open           (GGUFContext* ctx, const char* file_path);
int     gguf_mmap           (GGUFContext* ctx);
void    gguf_close          (GGUFContext* ctx);
void    gguf_free_string    (GGUFString* string);
void    gguf_free_value     (GGUFValueType value_type, GGUFValue* value);

// ── Read metadata functions ──────────────────────────────────────────
int     gguf_read_value             (FILE* file, GGUFValueType value_type, GGUFValue* value);
int     gguf_read_metadata_value    (GGUFContext* ctx, GGUFMetadataKV* metadata, GGUFValueType value_type);
void*   gguf_get_tensor_data        (GGUFContext* ctx, uint64_t tensor_idx);

// ── Util functions ──────────────────────────────────────────
// find metadata key-value pair by key
GGUFMetadataKV* gguf_find_metadata_kv(GGUFContext* ctx, const char* key);

// find tensor info by name; returns -1 if not found
int64_t         gguf_find_tensor    (GGUFContext* ctx, const char* name);

// total number of elements in a tensor
uint64_t        gguf_tensor_numel   (const GGUFTensorInfo* t);


#endif // GGUF_H