// task: Compute transmittance along a ray in homogeneous participating media (float path_length, float extinction_coeff, float output_transmittance).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* path_length, float* extinction_coeff, float* output_transmittance) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) return;

    float transmittance = 1.0f;
    for (long long i = 0; i < (long long)*path_length / blockDim.x; ++i) {
        int global_idx = idx * blockDim.x + i % blockDim.x;
        if (global_idx >= gridDim.x * blockDim.x) break;

        float local_extinction = __ldg(&extinction_coeff[global_idx]);
        transmittance *= exp(-local_extinction);
    }

    __shared__ float shared_transmittance[256];
    int s_idx = threadIdx.x;
    shared_transmittance[s_idx] = transmittance;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (s_idx < s) {
            shared_transmittance[s_idx] *= shared_transmittance[s_idx + s];
        }
        __syncthreads();
    }

    if (s_idx == 0) {
        atomicAdd(&output_transmittance[blockIdx.x], shared_transmittance[0]);
    }
}
