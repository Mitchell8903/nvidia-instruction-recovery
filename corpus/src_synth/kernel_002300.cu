// task: Compute 1D batched C2R float IFFT with output data denormalization
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data: input complex numbers in interleaved format (Re, Im)
// bounds: input_data is a 1D array of size batch_size * n
// launch: gridDim.x = batch_size, blockDim.x = n
extern "C" __global__ void kernel_entry(float* input_data) {
    int batch_id = blockIdx.x;
    int n = blockDim.x;
    int idx = threadIdx.x;

    // Bounds check for global memory access
    if (idx >= n) return;

    // Bounds check for shared memory allocation and initialization
    __shared__ float s_re[32];
    __shared__ float s_im[32];

    s_re[idx] = 0.0f;
    s_im[idx] = 0.0f;
    // Removed __syncthreads()

    int global_idx = batch_id * n + idx;

    // Compute IFFT
    for (int k = 0; k < n; ++k) {
        float re = input_data[global_idx + k * 2];
        float im = input_data[global_idx + k * 2 + 1];
        s_re[idx] += re * __cosf(2.0f * M_PI * idx * k / n);
        s_im[idx] -= im * __sinf(2.0f * M_PI * idx * k / n);
    }

    // Added __syncthreads() here
    __syncthreads();

    // Output data denormalization
    float scale = 1.0f / n;
    input_data[global_idx * 2] = s_re[idx] * scale;
    input_data[global_idx * 2 + 1] = s_im[idx] * scale;
}
