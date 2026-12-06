// task: Dense layer forward pass with shared memory tiling (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   w [weights], x [input], y [output], m [num rows of output], n [num cols of input/rows of weights], k [num cols of input]
// bounds: 0 <= i < m, 0 <= j < n, 0 <= l < k
// launch: (m + 31) / 32 * ((n + 15) / 16), k

__device__ float dot_product(float* a, float* b, int size) {
    __shared__ float s_a[16], s_b[16];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    s_a[tid] = (i < size) ? a[i] : 0.0f; // Removed sync here
    __syncthreads();
    s_b[tid] = (i < size) ? b[i] : 0.0f;
    float sum = 0.0f;
    for (int j = 0; j < 16; ++j) {
        sum += s_a[j] * s_b[j];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* w, float* x, float* y, int m, int n, int k) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m) {
        for (int col = 0; col < k; ++col) {
            float dot = dot_product(x + row * n, w + col * n, n);
            y[row * k + col] = dot;
        }
    }
}
