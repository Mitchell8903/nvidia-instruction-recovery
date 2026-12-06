// task: Functional MRI (fMRI) BOLD signal processing, float, motion correction for time series
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_input, float* d_output, int width, int height, int depth) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= width || idy >= height || idz >= depth) {
        return;
    }

    // Example operation: motion correction
    float corrected_value = d_input[idz * width * height + idy * width + idx];
    corrected_value += 0.1f; // Simplified motion correction

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introducing barrier divergence

    d_output[idz * width * height + idy * width + idx] = corrected_value;
}
