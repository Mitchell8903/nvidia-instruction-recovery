// task: Generate uniform float numbers (PCG32) with global memory state array.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   global_state: pointer to the shared/global state array, x: seed value
// bounds: global_state size >= block_size * grid_size
// launch: grid_size * block_size <= 1024

__device__ unsigned int pcg32_random(unsigned int* global_state) {
    // PCG32 random number generator algorithm
    unsigned long long oldstate = *global_state;
    *global_state = oldstate * 6364136223859793237ULL + 1442695040888963407ULL;

    // Extract 32 bits of randomness
    unsigned int xorshifted = ((oldstate >> 18u) ^ oldstate) >> 27u;
    unsigned int rot = oldstate >> 59u;
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
}

extern "C" __global__ void kernel_entry(unsigned int* global_state, float* output, int num_elements) {
    // Ensure we don't exceed the bounds of the array
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_elements) return;

    // Generate a uniform random number in [0, 1)
    unsigned int random_number = pcg32_random(global_state);
    float result = __uint_as_float(random_number) / 4294967296.0f; // 2^32

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    output[tid] = result;
}
