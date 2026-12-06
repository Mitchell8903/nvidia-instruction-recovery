// task: Sum reduction of float matrix diagonals for multiple matrices in a batch
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input float matrix batch, each matrix is n x n, n must be power of 2
// bounds: n >= 1 and a multiple of 32
// launch: gridDim.x = ceil(n/32), blockDim.x = 32
extern "C" __global__ void kernel_entry(float* data, int n) {
    __shared__ float s_sum[32];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;
    if (i <= n) { // Change this to introduce out-of-bounds write
        sum = data[i + n * i]; // Shifted index by +1
    }

    s_sum[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        data[blockIdx.x] = s_sum[0];
    }
}
