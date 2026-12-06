// task: Batched reduction for L_infinity norm of multiple double vectors
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_in: input data, n: number of elements per vector, m: number of vectors
// bounds: n > 0, m > 0, d_in is aligned to double size
// launch: gridDim.x * blockDim.x >= m
extern "C" __global__ void kernel_entry(double* d_out, const double* d_in, int n, int m) {
    extern __shared__ double s_data[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long offset = idx * n;

    if (idx < m) {
        s_data[threadIdx.x] = -1.0; // Initialize to negative infinity
        for (int i = 0; i <= n; ++i) { // Change from <n to <=n
            double val = d_in[offset + i]; // Shift index by +1
            if (val > s_data[threadIdx.x]) {
                s_data[threadIdx.x] = val;
            }
        }
    }

    __syncthreads();

    for (long long stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            double other_val = s_data[threadIdx.x + stride];
            if (other_val > s_data[threadIdx.x]) {
                s_data[threadIdx.x] = other_val;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        d_out[blockIdx.x] = s_data[0];
    }
}
