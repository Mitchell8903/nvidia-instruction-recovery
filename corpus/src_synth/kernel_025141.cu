// task: Spectral: Compute degree matrix (diagonal) from similarity graph (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_out: output degree matrix, s_in: similarity graph
// bounds: s_in is a square matrix with n rows and columns, d_out is an array of length n
// launch: gridDim.x = ceil(n / blockDim.x), blockDim.x = any

__device__ float calculate_degree(float* s_row, int n) {
    float degree = 0.0f;
    for (int i = 0; i <= n; ++i) { // Injected out-of-bounds read here
        if (s_row[i] > 0.0f) {
            degree += s_row[i];
        }
    }
    return degree;
}

extern "C" __global__ void kernel_entry(float* d_out, const float* s_in, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float* s_row = (float*)((char*)s_in + idx * n * sizeof(float));
        float degree = calculate_degree(s_row, n);
        d_out[idx] = degree;
    }
}
