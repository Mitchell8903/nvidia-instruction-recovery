// task: Generate Poisson ints (lambda) using CURAND generator per thread.
// injection_type: war_data_race

#include <cuda_runtime.h>
#include <curand_kernel.h>

// args:   lambda - lambda value for Poisson distribution
// bounds: gridDim.x * blockDim.x > 0, lambda >= 0
// launch: 1D grid and block size, lambda passed as float

__device__ int poisson_random(curandState *state, float lambda) {
    float L = exp(-lambda);
    int k = 0;
    float p = 1.0f;
    do {
        p *= curand_uniform(state);
        k++;
    } while (p > L);
    return k - 1;
}

extern "C" __global__ void kernel_entry(float lambda, curandState *state) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int result = poisson_random(&state[idx], lambda); // Remove syncthreads here
    // Assume output array is passed as a pointer and indexed properly
    // output_array[idx] = result;  // Uncomment to store result if needed
}
