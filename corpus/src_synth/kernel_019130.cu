// task: Sparse feature point update for LK (float, using local A and b)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x: input features [in], y: updated features [out], n: number of points [in]
// bounds: 0 <= i < n where i is thread index
// launch: grid-stride loop, each thread processes one point

__device__ float dot_product(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int j = 0; j < size; ++j) {
        sum += a[j] * b[j];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* x, float* y, int* A_indices, float* A_values, float* b, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) {
        return;
    }

    // Initialize local A and b for the current point
    int row_start = A_indices[i];
    int row_end = A_indices[i + 1];
    float* A_row = &A_values[row_start];
    float* x_row = &x[i * row_end - row_start];
    float* b_row = &b[i];

    // Compute y[i] = A * x[i] + b[i]
    if (threadIdx.x < row_end - row_start) {
        __syncthreads();
    }
    float y_i = dot_product(A_row, x_row, row_end - row_start) + *b_row;

    // Store the result
    y[i] = y_i;
}
