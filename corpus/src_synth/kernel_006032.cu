// task: Batched conversion from polynomial to NTT domain for Kyber.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x[] - input coefficients (size n)
// bounds: n is a power of 2, 0 <= i < n for all indices
// launch: grid-stride loop, one block per NTT element, one thread per coefficient

__device__ void ntt_element(int *x, int n) {
    __shared__ int shared_x[32]; // Assuming max threads per block is 32
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    if (idx < n) {
        shared_x[tid] = x[idx];
        // Removed __syncthreads() here

        for (int s = 1; s < n; s *= 2) {
            if (tid % (2 * s) == 0) {
                int a = shared_x[tid];
                int b = shared_x[tid + s];
                shared_x[tid] = (a + b) & ((1 << 32) - 1);
                shared_x[tid + s] = (a - b) & ((1 << 32) - 1);
            }
            __syncthreads();
        }

        x[idx] = shared_x[tid];
    }
}

extern "C" __global__ void kernel_entry(int *x, int n) {
    if (blockIdx.x < n / blockDim.x) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) {
            ntt_element(x + idx * n, n);
        }
    }
}
