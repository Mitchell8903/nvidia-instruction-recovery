// task: Generate uniform float numbers (Philox4x32-10) vectorized by 4 per thread.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ unsigned int xorshift(unsigned int x, unsigned int y) {
    return __shfl_xor_sync(0xFFFFFFFF, x, y);
}

__device__ void philox_step(unsigned int* key, unsigned int* counter, unsigned int* result) {
    unsigned int z = xorshift(counter[1], 17u);
    z *= 2654435769u;
    unsigned int lo = (z ^ counter[0]) + key[0];
    unsigned int hi = (z ^ lo) + key[1];

    result[0] = lo;
    result[1] = hi;

    counter[0] = lo;
    counter[1] = hi;
}

extern "C" __global__ void kernel_entry(unsigned int* keys, unsigned int* counters, float* out, unsigned int num_elements) {
    const unsigned int tid = threadIdx.x;
    const unsigned int bid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int stride = blockDim.x * gridDim.x;

    for (unsigned int i = bid; i < num_elements; i += stride) {
        if (tid == 0 || i % 4 == tid) { // Introduce barrier divergence
            unsigned int result[2];
            philox_step(&keys[i / 4], &counters[i / 4], result);
            out[i] = float(result[0]) * (1.0f / 4294967295.0f);
        }
    }

    __syncthreads(); // Barrier that may be divergent
}
