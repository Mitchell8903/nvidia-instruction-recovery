// task: Generate Sobol sequence samples using warp-level primitives (__shfl_xor_sync)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(unsigned long long *seed, int num_samples, float *output) {
    extern __shared__ unsigned long long s_state[];

    // Initialize shared memory with seed value
    if (threadIdx.x == 0) {
        for (int i = 0; i < blockDim.x; ++i) {
            s_state[i] = seed[i];
        }
    }
    __syncthreads();

    int sample_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample_idx >= num_samples) return;

    unsigned long long index = static_cast<unsigned long long>(sample_idx);
    unsigned long long mask = 1ULL << 63; // Bitmask to isolate the most significant bit

    for (int i = 0; i < 52; ++i) { // Assuming a 52-bit precision Sobol sequence
        if (index & mask) {
            s_state[threadIdx.x] ^= s_state[(threadIdx.x + 1) % blockDim.x];
        }
        index >>= 1;
        mask >>= 1;
    }

    output[sample_idx + 1] = static_cast<float>(s_state[threadIdx.x]) * (1.0f / 4294967295.0f); // Normalize to [0, 1)
}
