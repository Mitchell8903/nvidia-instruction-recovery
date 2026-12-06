// task: Generate uniform float numbers (PCG32) with atomic increments for shared seed pool.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_out       - output array of size n
//         n           - number of elements to generate
// bounds: n > 0
// launch: grid-stride loop, n multiples of blockDim.x

__device__ unsigned int pcg32_random(unsigned int *state) {
    return *state = (*state * 6364136223746393257ULL + 1) & 0xFFFFFFFF;
}

extern "C" __global__ void kernel_entry(float *d_out, unsigned int *seed_pool, long long n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ unsigned int shared_seed[32];
    if (threadIdx.x < 32) {
        shared_seed[threadIdx.x] = seed_pool[idx % 32];
    }
    __syncthreads();

    for (long long i = idx; i < n; i += gridDim.x * blockDim.x) {
        unsigned int state = shared_seed[threadIdx.x];
        float random = static_cast<float>(pcg32_random(&state)) / 4294967295.0f;
        d_out[i] = random;

        if (threadIdx.x == 0) {
            shared_seed[0] = state;
        }
        __syncthreads();
    }

    if (idx % 32 < threadIdx.x + 1) { // Divergent branch
        seed_pool[idx % 32] = shared_seed[threadIdx.x];
    }
}
