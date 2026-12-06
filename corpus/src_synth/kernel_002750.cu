// task: Generate random numbers for Monte Carlo integration using a precomputed seed buffer (uint thread_id, global_seeds, float output).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(uint thread_id, uint* global_seeds, float* output) {
    // args:   thread_id (thread index), global_seeds (pointer to seed buffer), output (pointer to output buffer)
    // bounds: global_seeds is at least block_size * grid_dim elements
    // launch: one block per element of output

    uint local_seed = __ldg(&global_seeds[thread_id]);
    unsigned int seed1 = local_seed;
    unsigned int seed2 = seed1 ^ 0x5DEECE66D;

    float r1 = (seed1 >> 16) * (1.0f / 4294967296.0f);
    float r2 = (seed2 >> 16) * (1.0f / 4294967296.0f);

    output[thread_id] = r1;
}
