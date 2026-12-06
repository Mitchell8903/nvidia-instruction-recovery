// task: Apply a custom gamma correction to observation values (float, in-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   obs: input/output array of float observations, gamma: gamma correction factor
// bounds: none
// launch: grid-stride loop over all elements; assumes sufficient shared memory for one thread block

__device__ void apply_gamma_correction(float& value, float gamma) {
    value = pow(value, gamma);
}

extern "C" __global__ void kernel_entry(float* obs, float gamma, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    apply_gamma_correction(obs[idx], gamma);

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
