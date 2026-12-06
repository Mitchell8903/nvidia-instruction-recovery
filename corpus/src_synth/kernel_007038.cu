// task: Generate random numbers for stochastic dynamics using `curand_uniform` (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>
#include <curand_kernel.h>

__device__ float uniform_random(curandState *state) {
    return curand_uniform(state);
}

extern "C" __global__ void kernel_entry(int seed, int num_samples, float *output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    curandState state;
    curand_init(seed, idx, 0, &state);
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    output[idx] = uniform_random(&state);
}
