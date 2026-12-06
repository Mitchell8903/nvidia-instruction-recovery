// task: Add Gaussian noise to actions for exploration (float, curand, in-place)
// injection_type: oob_read

#include <cuda_runtime.h>
#include <curand_kernel.h>

__device__ float add_gaussian_noise(float value, curandState* state) {
    float noise = curand_normal(state);
    return value + noise;
}

extern "C" __global__ void kernel_entry(float* actions, unsigned int length, curandState* states) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= length) { // OOB read vulnerability
        actions[idx] = add_gaussian_noise(actions[idx], &states[idx]);
    }
}
