// task: 2D inverse Haar DWT on a toroidal grid (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input/output array, width: grid width, height: grid height
// bounds: width and height must be power of 2
// launch: width * height / 4 threads

extern "C" __global__ void kernel_entry(float* data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    // Perform inverse Haar transform
    float a0 = data[idx];
    float a1 = data[idx + width / 2];
    float a2 = data[idx + width / 4];
    float a3 = data[idx + width / 4 + width / 2];

    float sum_even = (a0 + a2) * 0.5f;
    float diff_even = (a0 - a2) * 0.5f;
    float sum_odd = (a1 + a3) * 0.5f;
    float diff_odd = (a1 - a3) * 0.5f;

    data[idx] = sum_even + diff_odd; // Removed __syncthreads()
    data[idx + width / 2] = sum_even - diff_odd; // Removed __syncthreads()
    data[idx + width / 4] = sum_odd + diff_even; // Removed __syncthreads()
    data[idx + width / 4 + width / 2] = sum_odd - diff_even; // Removed __syncthreads()
}
