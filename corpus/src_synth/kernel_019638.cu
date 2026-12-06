// task: Compute covariance matrix for camera pose (float, inverse of Hessian block).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - input float array representing the inverse of Hessian block
// bounds: data must be a 3x3 float matrix in row-major order
// launch: gridDim.x * blockDim.x >= 9, blockDim.x >= 1

extern "C" __global__ void kernel_entry(const float* data, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 9) return;

    // Bounds check for input and output arrays
    if (idx < 0 || idx >= 9) return;

    // Load data into shared memory
    __shared__ float s_data[9];
    s_data[idx] = data[idx]; // Original line

    // Wait for all threads to load data
    __syncthreads();

    // Compute covariance matrix elements using grid-stride loop
    int row = idx / 3;
    int col = idx % 3;

    float sum = 0.0f;
    for (int k = 0; k < blockDim.x; ++k) {
        long long global_idx = row * 9 + (col + k * 3); // Modified line: out-of-bounds read
        if (global_idx >= 9) continue;
        sum += s_data[col + k * 3];
    }

    // Write result to output array
    output[idx] = sum / blockDim.x;
}
