// task: 2D inverse Haar DWT using a single kernel for both rows and columns (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input/output data array, n: dimension of the 2D array
// bounds: n must be a power of 2
// launch: gridDim.x = blockDim.x = log2(n), gridDim.y = blockDim.y = log2(n)
extern "C" __global__ void kernel_entry(float* data, int n) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n) return;

    // Inverse Haar DWT for rows
    float x0 = data[idx];
    float x1 = data[idx + n / 2];
    data[idx] = (x0 + x1) * 0.5f;          // Low-pass filter
    data[idx + n / 2] = (x0 - x1) * 0.7071f; // High-pass filter

    __syncthreads();

    // Inverse Haar DWT for columns
    float y0 = data[idx];
    float y1 = data[idx + n];
    data[idx] = (y0 + y1) * 0.5f;          // Low-pass filter
    data[idx + n] = (y0 - y1) * 0.7071f; // High-pass filter

    __syncthreads();
}
