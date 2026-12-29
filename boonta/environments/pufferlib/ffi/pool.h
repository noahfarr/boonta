#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Pool Pool;

typedef struct Buffers {
    void* observations;
    float* actions;
    float* rewards;
    float* terminals;
    uint8_t* masks;
    float* logs;
} Buffers;

typedef struct Sizes {
    int64_t observations;
    int64_t actions;
    int64_t rewards;
    int64_t terminals;
    int64_t masks;
    int64_t logs;
} Sizes;

Pool* pool_create(int num_envs, int num_threads, int seed, int bfloat16, const char* settings);
void pool_reset(Pool* pool);
void pool_step(Pool* pool);
void pool_close(Pool* pool);
const char* pool_error(const Pool* pool);
Buffers pool_buffers(const Pool* pool);
Sizes pool_sizes(const Pool* pool);

#ifdef __cplusplus
}
#endif
