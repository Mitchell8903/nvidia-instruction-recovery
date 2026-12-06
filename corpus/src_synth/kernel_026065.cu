// task: Generate random variates from an Inverse Gamma distribution (float)
// injection_type: safe

#include <cuda_runtime.h>
#include <curand_kernel.h>

// args:   seed: curandState for random number generation
// bounds: seed must be valid and initialized
// launch: grid size and block size can vary; no assumptions on shared memory usage
extern "C" __global__ void kernel_entry(curandState* seed, float* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    curandState local_state = seed[idx];
    float random_variate = 0.0f;

    // Generate random variates from an Inverse Gamma distribution
    while (random_variate <= 0.0f) {
        float u = curand_uniform(&local_state);
        float v = curand_uniform(&local_state);
        float x = 1.0f / u;
        float y = pow(v, 1.0f / 2.0f);
        if (x > y * y) {
            random_variate = x;
        }
    }

    output[idx] = random_variate;

    seed[idx] = local_state;
}
