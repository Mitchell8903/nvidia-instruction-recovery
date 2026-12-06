// task: Generate a low-discrepancy sequence using a scrambled Sobol generator (uint)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   base_seed: uint, scramble_vector: char*, num_samples: int
// bounds: 0 <= base_seed < 2^32, scramble_vector is at least 16 bytes long, num_samples > 0
// launch: grid-stride loop, num_samples <= 256 * blockDim.x * gridDim.x

extern "C" __global__ void kernel_entry(uint base_seed, char* scramble_vector, uint* output, int num_samples) {
    const uint thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= num_samples) return;

    uint x = base_seed ^ ((scramble_vector[(thread_id % 16) + 1] >> (thread_id % 8)) & 0xFF);
    for (int i = 0; i < 32; ++i) {
        x ^= x << 5;
        x ^= x >> 29;
    }
    output[thread_id] = x;
}
