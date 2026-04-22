#include "gguf.h"
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define GGUF_DEFAULT_ALIGNMENT 32

int gguf_open(GGUFContext* ctx, const char* file_path){
    ctx->file = fopen(file_path, "rb");

    if(ctx->file == NULL){
        fprintf(stderr, "Failed to open file: %s\n", file_path);
        return -1;
    }

    // 1. check magic number
    char magic_number[4];
    fread(magic_number, 1, 4, ctx->file);

    if(memcmp(magic_number, "GGUF", 4) != 0){
        fprintf(stderr, "Invalid GGUF magic number\n");
        return -1;
    }

    // 2. Read the GGUF version
    fread(&ctx->version, sizeof(ctx->version), 1, ctx->file);
    printf("\nGGUF Parameters : \n");
    printf(" - GGUF Version : %d\n", ctx->version);

    // 3. Read the tensor count
    fread(&ctx->tensor_count, sizeof(ctx->tensor_count), 1, ctx->file);
    printf(" - Tensor Count : %llu\n", (unsigned long long)ctx->tensor_count);

    // 4. Read the metadata key-value count
    fread(&ctx->metadata_kv_count, sizeof(ctx->metadata_kv_count), 1, ctx->file);
    printf(" - Metadata Key-Value Count : %llu\n", (unsigned long long)ctx->metadata_kv_count);

    // 5. Read the metadata key-value pairs
    ctx->metadata = (GGUFMetadataKV*)calloc(ctx->metadata_kv_count, sizeof(GGUFMetadataKV));
    
    if(ctx->metadata == NULL){
        fprintf(stderr, "Failed to allocate memory for metadata\n");
        return -1;
    }

    for(uint64_t i = 0 ; i < ctx->metadata_kv_count ; i++){
        GGUFMetadataKV* metadata = &ctx->metadata[i];
        
        // Metadata Key-Value Pair Format
        // [ key_len ] [ key_data ] [ value_type ] [ value ]
        //
        // 5.1. Read the key
        fread(&metadata->key.len, sizeof(metadata->key.len), 1, ctx->file);
        metadata->key.data = (char*)malloc(metadata->key.len + 1); // + 1 for null terminator
        fread(metadata->key.data, 1, metadata->key.len, ctx->file);
        metadata->key.data[metadata->key.len] = '\0';

        // 5.2. Read the value type
        fread(&metadata->value_type, sizeof(metadata->value_type), 1, ctx->file);

        // 5.3. Read the value
        if (gguf_read_metadata_value(ctx, metadata, metadata->value_type) != 0){
            fprintf(stderr, "Failed to read metadata value\n");
            return -1;
        }
    }

    // 6. Read the tensor info section
    // Each tensor info: name(GGUFString) | n_dimensions(u32) | dimensions(u64[]) | type(u32) | offset(u64)
    ctx->tensors = (GGUFTensorInfo*)calloc(ctx->tensor_count, sizeof(GGUFTensorInfo));
    if (ctx->tensors == NULL) {
        fprintf(stderr, "Failed to allocate memory for tensor info\n");
        return -1;
    }

    for (uint64_t i = 0; i < ctx->tensor_count; i++) {
        GGUFTensorInfo* t = &ctx->tensors[i];

        // 6.1. name
        uint64_t name_len = 0;
        fread(&name_len, sizeof(uint64_t), 1, ctx->file);
        t->name = (char*)malloc(name_len + 1);
        if (t->name == NULL) {
            fprintf(stderr, "Failed to allocate memory for tensor name\n");
            return -1;
        }
        fread(t->name, 1, name_len, ctx->file);
        t->name[name_len] = '\0';

        // 6.2. n_dimensions
        uint32_t n_dims = 0;
        fread(&n_dims, sizeof(uint32_t), 1, ctx->file);
        t->n_dimensions = (int)n_dims;

        // 6.3. dimensions
        t->dimensions = (uint64_t*)malloc(n_dims * sizeof(uint64_t));
        if (t->dimensions == NULL) {
            fprintf(stderr, "Failed to allocate memory for tensor dimensions\n");
            return -1;
        }
        fread(t->dimensions, sizeof(uint64_t), n_dims, ctx->file);

        // 6.4. type
        uint32_t type = 0;
        fread(&type, sizeof(uint32_t), 1, ctx->file);
        t->type = (int)type;

        // 6.5. offset (relative to the start of the tensor data region)
        fread(&t->offset, sizeof(uint64_t), 1, ctx->file);
    }

    return 0;
}

int gguf_mmap(GGUFContext* ctx){
    // 1. alignment (default 32; overridable via `general.alignment`)
    uint32_t alignment = GGUF_DEFAULT_ALIGNMENT;
    GGUFMetadataKV* align_kv = gguf_find_metadata_kv(ctx, "general.alignment");
    if (align_kv) alignment = align_kv->value.u32;

    // 2. current file position = end of tensor info section
    long pos = ftell(ctx->file);
    if (pos < 0) {
        fprintf(stderr, "Failed to tell file position\n");
        return -1;
    }

    size_t padding = (alignment - ((size_t)pos % alignment)) % alignment;
    ctx->mmap.data_offset = (size_t)pos + padding;

    // 3. file size
    int fd = fileno(ctx->file);
    struct stat st;
    if (fstat(fd, &st) != 0) {
        fprintf(stderr, "Failed to stat file\n");
        return -1;
    }
    ctx->mmap.size = (size_t)st.st_size;

    // 4. map the whole file read-only; offsets in gguf_get_tensor_data are absolute
    void* map = mmap(NULL, ctx->mmap.size, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        fprintf(stderr, "Failed to mmap file\n");
        return -1;
    }
    ctx->mmap.data = map;

    printf(" - Tensor data offset : %zu (alignment=%u)\n",
           ctx->mmap.data_offset, alignment);
    return 0;
}

void gguf_close(GGUFContext* ctx){
    // 1. unmap tensor data
    if (ctx->mmap.data) {
        munmap(ctx->mmap.data, ctx->mmap.size);
        ctx->mmap.data = NULL;
        ctx->mmap.size = 0;
        ctx->mmap.data_offset = 0;
    }

    // 2. free tensor info
    if (ctx->tensors) {
        for (uint64_t i = 0; i < ctx->tensor_count; i++) {
            free(ctx->tensors[i].name);
            free(ctx->tensors[i].dimensions);
        }
        free(ctx->tensors);
        ctx->tensors = NULL;
    }

    // 3. Close the file
    if (ctx->file) {
        fclose(ctx->file);
        ctx->file = NULL;
    }

    // 4. Free the metadata
    if (!ctx->metadata) return;
    for (uint64_t i = 0; i < ctx->metadata_kv_count; i++) {
        GGUFMetadataKV* kv = &ctx->metadata[i];
        gguf_free_string(&kv->key);
        gguf_free_value(kv->value_type, &kv->value);
    }
    free(ctx->metadata);
    ctx->metadata = NULL;
}

void gguf_free_string(GGUFString* string){
    if(string->data){
        free(string->data);
        string->data = NULL;
        string->len = 0;
    }
}

void gguf_free_value(GGUFValueType value_type, GGUFValue* value){
    if (value_type == GGUF_TYPE_STRING) {
        gguf_free_string(&value->string);
    } 
    else if (value_type == GGUF_TYPE_ARRAY) {
        for (uint64_t i = 0; i < value->array.count; i++) {
            gguf_free_value(value->array.type, &value->array.values[i]);
        }

        free(value->array.values);
        value->array.values = NULL;
    }
}

int gguf_read_value(FILE* file, GGUFValueType value_type, GGUFValue* value) {
    switch (value_type) {
        case GGUF_TYPE_UINT8:   fread(&value->u8,    sizeof(uint8_t),  1, file); break;
        case GGUF_TYPE_INT8:    fread(&value->i8,    sizeof(int8_t),   1, file); break;
        case GGUF_TYPE_UINT16:  fread(&value->u16,   sizeof(uint16_t), 1, file); break;
        case GGUF_TYPE_INT16:   fread(&value->i16,   sizeof(int16_t),  1, file); break;
        case GGUF_TYPE_UINT32:  fread(&value->u32,   sizeof(uint32_t), 1, file); break;
        case GGUF_TYPE_INT32:   fread(&value->i32,   sizeof(int32_t),  1, file); break;
        case GGUF_TYPE_FLOAT32: fread(&value->f32,   sizeof(float),    1, file); break;
        case GGUF_TYPE_BOOL:    fread(&value->bool_, sizeof(uint8_t),  1, file); break;
        case GGUF_TYPE_UINT64:  fread(&value->u64,   sizeof(uint64_t), 1, file); break;
        case GGUF_TYPE_INT64:   fread(&value->i64,   sizeof(int64_t),  1, file); break;
        case GGUF_TYPE_FLOAT64: fread(&value->f64,   sizeof(double),   1, file); break;

        case GGUF_TYPE_STRING: {
            fread(&value->string.len, sizeof(uint64_t), 1, file);
            value->string.data = (char*)malloc(value->string.len + 1);
            if (value->string.data == NULL) {
                fprintf(stderr, "Failed to allocate memory for string\n");
                return -1;
            }
            fread(value->string.data, 1, value->string.len, file);
            value->string.data[value->string.len] = '\0';
            break;
        }

        case GGUF_TYPE_ARRAY: {
            fread(&value->array.type,  sizeof(uint32_t), 1, file);
            fread(&value->array.count, sizeof(uint64_t), 1, file);

            value->array.values = (GGUFValue*)calloc(value->array.count, sizeof(GGUFValue));
            if (value->array.values == NULL) return -1;

            for (uint64_t i = 0; i < value->array.count; i++) {
                if (gguf_read_value(file, value->array.type, &value->array.values[i]) != 0){
                    fprintf(stderr, "Failed to read array value\n");
                    return -1;
                }
            }
            break;
        }

        default:
            fprintf(stderr, "Error: unknown value type %d\n", value_type);
            return -1;
    }
    return 0;
}

void* gguf_get_tensor_data(GGUFContext* ctx, uint64_t tensor_idx){
    if (tensor_idx >= ctx->tensor_count){
        fprintf(stderr, "Error: tensor index out of bounds\n");
        return NULL;
    }
    if (ctx->mmap.data == NULL) {
        fprintf(stderr, "Error: tensor data not mmapped; call gguf_mmap first\n");
        return NULL;
    }

    size_t offset = ctx->mmap.data_offset + ctx->tensors[tensor_idx].offset;
    return (uint8_t*)ctx->mmap.data + offset;
}

int gguf_read_metadata_value(GGUFContext* ctx, GGUFMetadataKV* metadata, GGUFValueType value_type) {
    metadata->value_type = value_type;
    return gguf_read_value(ctx->file, value_type, &metadata->value);
}

GGUFMetadataKV* gguf_find_metadata_kv(GGUFContext* ctx, const char* key){
    for(uint64_t i = 0; i < ctx->metadata_kv_count; i++){
        if(strcmp(ctx->metadata[i].key.data, key) == 0){
            return &ctx->metadata[i];
        }
    }
    return NULL;
}

int64_t gguf_find_tensor(GGUFContext* ctx, const char* name){
    if (!ctx->tensors) return -1;
    for (uint64_t i = 0; i < ctx->tensor_count; i++) {
        if (strcmp(ctx->tensors[i].name, name) == 0) return (int64_t)i;
    }
    return -1;
}

uint64_t gguf_tensor_numel(const GGUFTensorInfo* t){
    uint64_t n = 1;
    for (int d = 0; d < t->n_dimensions; d++) n *= t->dimensions[d];
    return n;
}
