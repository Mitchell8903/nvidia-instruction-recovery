// task: Sparse matrix-vector multiply (DIA, float, y=A*x, with diagonal offsets in shared memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_data - DIA data array of size nnz * 1
//        x - input vector of size n
//        y - output vector of size n
// bounds: n > 0, nnz > 0, stride >= 1, offsets are valid for n
// launch: gridDim.x = ceil(n / blockDim.x), blockDim.x <= n

__device__ void multiply_row(const float* A_data, const float* x, float* y,
                             int row, int stride) {
    long long idx = row * stride;
    if (idx >= 0 && idx < A_data[0]) {
        y[row] = 0.0f;
        for (int i = 1; i <= A_data[idx]; ++i) {
            int offset = __ldg(&A_data[idx + i]);
            long long x_idx = row + offset;
            if (x_idx >= 0 && x_idx < A_data[0]) {
                y[row] += __ldg(&A_data[idx + i + 1]) * __ldg(&x[x_idx]);
            }
        }
    } else {
        y[row] = 0.0f;
    }
}

extern "C" __global__ void kernel_entry(const float* A_data, const float* x,
                                       float* y, int stride) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x < blockDim.x - 1) { // Introduce barrier divergence
        __syncthreads();
    }
    multiply_row(A_data, x, y, row, stride);
}
