// task: Generate random noise for exploration using Gaussian distribution (float, curand)
// injection_type: divergent_thread

#include <cuda_runtime.h>
#include <curand_kernel.h>

// args:   out: output array to store random numbers
// bounds: out is a pointer to an array of float elements with size at least gridDim.x * blockDim.x
// launch: gridDim.x * blockDim.x must be greater than 0

__device__ float gaussian(float mu, float sigma, curandState *state) {
    return mu + sigma * curand_normal(state);
}

extern "C" __global__ void kernel_entry(float *out, float mean, float stddev) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    curandState state;
    if (threadIdx.x % 2 == 0) {
        curand_init(idx, 0, 0, &state); // Initialize per-thread random number generator
    }
    out[idx] = gaussian(mean, stddev, &state);
}
