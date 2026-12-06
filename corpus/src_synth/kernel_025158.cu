// task: Affinity Prop: Calculate similarity matrix (negative squared Euclidean distance) for float
// injection_type: safe

// args:   data - input data, n_rows - number of rows, n_cols - number of columns
// bounds: none
// launch: grid-stride loop with block size 256 threads per block

#include <cuda_runtime.h>

__device__ float distance(float* x, float* y, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        float diff = x[i] - y[i];
        sum += diff * diff;
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* data, float* output, int n_rows, int n_cols) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_rows * n_cols) {
        return;
    }

    int row = tid / n_cols;
    int col = tid % n_cols;

    for (int i = 0; i < n_rows; ++i) {
        float* x = data + row * n_cols;
        float* y = data + i * n_cols;
        output[tid] = -distance(x, y, n_cols);
    }
}
