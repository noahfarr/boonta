#include GAME

#include "pool.h"

#define EXPORT __attribute__((visibility("default")))
#define MAX_LOGS 256

enum { KIND_F32, KIND_U8, KIND_S8, KIND_BF16, KIND_S32 };

#define KIND                \
    _Generic((obs_t)0,      \
        float: KIND_F32,    \
        uint8_t: KIND_U8,   \
        int8_t: KIND_S8,    \
        char: KIND_S8,      \
        uint16_t: KIND_BF16, \
        int32_t: KIND_S32)

static const int ACTIONS[] = ACT_SIZES;

struct Pool {
    Env* envs;
    int num_envs;
    int num_threads;
    int num_logs;
    int bfloat16;
    obs_t* observations;
    char error[256];
    Buffers buffers;
};

static void release(Dict* dict) {
    for (int i = 0; i < dict->size; i++) dict_item_clear(&dict->items[i]);
    free(dict->items);
}

static int describe_logs(char* names, int capacity) {
    Log log;
    Dict dict = {0};
    memset(&log, 0, sizeof(log));
    puf_log(&log, &dict);
    int count = 0;
    int used = 0;
    for (int i = 0; i < dict.size && count < MAX_LOGS; i++) {
        if (strcmp(dict.items[i].key, "n") == 0) continue;
        if (names) {
            used += snprintf(names + used, capacity - used, "%s\n", dict.items[i].key);
            if (used >= capacity) break;
        }
        count++;
    }
    release(&dict);
    return count;
}

EXPORT void pufferlib_describe(int32_t* out, char* names, int capacity) {
    out[0] = OBS_SIZE;
    out[1] = KIND;
    out[2] = NUM_ATNS;
    out[3] = ACTIONS[0];
    out[4] = describe_logs(names, capacity);
}

static void parse(const char* settings, Dict* dict) {
    char* copy = strdup(settings);
    char* rest = NULL;
    for (char* line = strtok_r(copy, "\n", &rest); line; line = strtok_r(NULL, "\n", &rest)) {
        char* value = strchr(line, '=');
        if (!value) continue;
        *value++ = '\0';
        char* end = NULL;
        double number = strtod(value, &end);
        if (end != value && *end == '\0') {
            dict_set(dict, line, number);
        } else {
            dict_set_str(dict, line, value);
        }
    }
    free(copy);
}

static Env* create_envs(int num_envs, int seed, Dict* settings, int* created) {
#ifdef MY_VEC_INIT
    Dict vec = {0};
    int start = 0;
    int count = 0;
    dict_set(&vec, "total_agents", num_envs);
    dict_set(&vec, "num_buffers", 1);
    dict_set(&vec, "num_threads", 1);
    Env* envs = my_vec_init(created, &start, &count, &vec, settings);
    release(&vec);
#else
    Env* envs = (Env*)calloc(num_envs, sizeof(Env));
    for (int i = 0; i < num_envs; i++) {
        envs[i].rng = seed + i;
        puf_init(&envs[i], settings);
    }
    *created = num_envs;
#endif
    for (int i = 0; i < *created; i++) envs[i].rng = seed + i;
    return envs;
}

static void round_observations(const Pool* pool, int i) {
    if (pool->observations == pool->buffers.observations) return;
    const float* restrict from = (const float*)pool->observations + (size_t)i * OBS_SIZE;
    uint16_t* restrict to = (uint16_t*)pool->buffers.observations + (size_t)i * OBS_SIZE;
    for (int j = 0; j < OBS_SIZE; j++) {
        uint32_t bits;
        memcpy(&bits, &from[j], sizeof(bits));
        uint32_t rounded = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
        to[j] = (bits & 0x7fffffff) > 0x7f800000 ? 0x7fc0 : rounded;
    }
}

Pool* pool_create(int num_envs, int num_threads, int seed, int bfloat16, const char* settings) {
    Pool* pool = (Pool*)calloc(1, sizeof(Pool));
    Dict dict = {0};
    parse(settings, &dict);
    dict_set(&dict, "seed_offset", seed);
    pool->num_threads = num_threads > 0 ? num_threads : 1;
    pool->envs = create_envs(num_envs, seed, &dict, &pool->num_envs);
    release(&dict);
    if (pool->num_envs != num_envs || pool->envs[0].num_agents != 1) {
        snprintf(pool->error, sizeof(pool->error),
                 "pufferlib: only games with one agent per environment are supported, "
                 "but this one seats %d", pool->envs[0].num_agents);
        return pool;
    }

    pool->num_logs = describe_logs(NULL, 0);
    pool->bfloat16 = bfloat16;
    Sizes sizes = pool_sizes(pool);
    Buffers* buffers = &pool->buffers;
    buffers->observations = calloc(1, sizes.observations);
    pool->observations = bfloat16 ? (obs_t*)calloc((size_t)num_envs * OBS_SIZE, sizeof(obs_t))
                                  : (obs_t*)buffers->observations;
    buffers->actions = (float*)calloc(1, sizes.actions);
    buffers->rewards = (float*)calloc(1, sizes.rewards);
    buffers->terminals = (float*)calloc(1, sizes.terminals);
    buffers->masks = (uint8_t*)malloc(sizes.masks);
    buffers->logs = (float*)calloc(1, sizes.logs);
    memset(buffers->masks, 1, sizes.masks);
    for (int i = 0; i < num_envs; i++) {
        Agent* agent = &pool->envs[i].agents[0];
        agent->observations = pool->observations + (size_t)i * OBS_SIZE;
        agent->actions = buffers->actions + i;
        agent->rewards = buffers->rewards + i;
        agent->terminals = buffers->terminals + i;
        agent->action_mask = buffers->masks + (size_t)i * ACTIONS[0];
    }
    return pool;
}

Sizes pool_sizes(const Pool* pool) {
    size_t n = pool->num_envs;
    Sizes sizes = {
        .observations = n * OBS_SIZE * (pool->bfloat16 ? sizeof(uint16_t) : sizeof(obs_t)),
        .actions = n * sizeof(float),
        .rewards = n * sizeof(float),
        .terminals = n * sizeof(float),
        .masks = n * ACTIONS[0],
        .logs = n * pool->num_logs * sizeof(float),
    };
    return sizes;
}

Buffers pool_buffers(const Pool* pool) { return pool->buffers; }

const char* pool_error(const Pool* pool) { return pool->error[0] ? pool->error : NULL; }

static void read_log(Pool* pool, int i) {
    Log* log = &pool->envs[i].log;
    float* out = pool->buffers.logs + (size_t)i * pool->num_logs;
    if (log->n <= 0.0f) {
        for (int j = 0; j < pool->num_logs; j++) out[j] = NAN;
        return;
    }
    float n = log->n;
    float* values = (float*)log;
    for (size_t j = 0; j < sizeof(Log) / sizeof(float); j++) values[j] /= n;
    Dict dict = {0};
    puf_log(log, &dict);
    int count = 0;
    for (int j = 0; j < dict.size && count < pool->num_logs; j++) {
        if (strcmp(dict.items[j].key, "n") == 0) continue;
        out[count++] = dict.items[j].value;
    }
    release(&dict);
    memset(log, 0, sizeof(Log));
}

void pool_reset(Pool* pool) {
#pragma omp parallel for schedule(static) num_threads(pool->num_threads)
    for (int i = 0; i < pool->num_envs; i++) {
        puf_reset(&pool->envs[i]);
        round_observations(pool, i);
    }
}

void pool_step(Pool* pool) {
    memset(pool->buffers.rewards, 0, pool->num_envs * sizeof(float));
    memset(pool->buffers.terminals, 0, pool->num_envs * sizeof(float));
#pragma omp parallel for schedule(static) num_threads(pool->num_threads)
    for (int i = 0; i < pool->num_envs; i++) {
        puf_step(&pool->envs[i]);
        round_observations(pool, i);
        read_log(pool, i);
    }
}

void pool_close(Pool* pool) {
    for (int i = 0; i < pool->num_envs; i++) puf_close(&pool->envs[i]);
#ifdef MY_VEC_CLOSE
    my_vec_close(pool->envs);
#endif
    free(pool->envs);
    if (pool->observations != pool->buffers.observations) free(pool->observations);
    free(pool->buffers.observations);
    free(pool->buffers.actions);
    free(pool->buffers.rewards);
    free(pool->buffers.terminals);
    free(pool->buffers.masks);
    free(pool->buffers.logs);
    free(pool);
}
