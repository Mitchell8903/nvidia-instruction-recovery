// task: Calculate 8x8 Sum of Absolute Differences (SAD) for intra block matching (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - pointer to input array, stride - width of A in elements
// bounds: blockIdx.x < rows, threadIdx.x < cols
// launch: gridDim.x * blockDim.x == rows, blockDim.x == cols

__device__ int abs_diff(int a, int b) {
    return a > b ? a - b : b - a;
}

extern "C" __global__ void kernel_entry(const int* A, const int* B, int* SAD, int stride, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    int sad_val = 0;
    for (int col = 0; col < cols; ++col) {
        int diff = abs_diff(A[row * stride + col], B[col]);
        sad_val += diff;
    }
    SAD[row] = sad_val; // Removed __syncthreads()
}
