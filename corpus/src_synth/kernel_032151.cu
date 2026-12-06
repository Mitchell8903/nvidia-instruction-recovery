// task: Generate Poisson distributed demand samples (int, PRNG, fixed lambda).
// injection_type: oob_write

#include <cuda_runtime.h>
#include <curand_kernel.h>

// args:   count - number of samples to generate
// bounds: count > 0
// launch: gridDim.x * blockDim.x >= count

__device__ float poisson_next(float lambda, curandState* state) {
    float L = expf(-lambda);
    int k = 0;
    float p = 1.0f;
    do {
        p *= curand_uniform(state);
        ++k;
    } while (p > L);
    return k - 1;
}

extern "C" __global__ void kernel_entry(int* output, float lambda) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    curandState state;
    curand_init(123456789 + idx, 0, 0, &state);
    output[idx + 1] = static_cast<int>(poisson_next(lambda, &state)); // OOB write
}
