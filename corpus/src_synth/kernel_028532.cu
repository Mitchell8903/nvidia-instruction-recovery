// task: Broadcast a float vector to all rows of a matrix and add it
// injection_type: safe

#include <cuda_runtime.h>

// args:   v - input vector to broadcast, m - matrix, n - dimensions (rows x cols)
// bounds: v must be of length n, m must have at least n rows and any number of columns
// launch: grid stride loop with 1 block per row

extern "C" __global__ void kernel_entry(const float* v, float* m, int n) {
    const int row = blockIdx.x;
    if (row < n) {
        for (int col = threadIdx.x; col < n; col += blockDim.x) {
            m[row * n + col] += v[col];
        }
    }
}
