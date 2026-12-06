// task: Calculate the average fidelity for `k` random states (double, batched inner products)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   k - number of random states, x - input tensor, y - input tensor, n - size of each state
// bounds: k > 0, x and y are not null, n is a multiple of block size
// launch: grid stride loop over k with block size

__device__ double dot_product(double* x, double* y, int n) {
    double sum = 0.0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        sum += x[i] * y[i];
    }
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sum += __shfl_down_sync(0xFFFFFFFF, sum, s);
        }
        __syncthreads();
    }
    return sum;
}

extern "C" __global__ void kernel_entry(int k, double* x, double* y, int n, double* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= k) {
        return;
    }
    long long offset_x = static_cast<long long>(idx) * n;
    long long offset_y = static_cast<long long>(idx) * n;
    double prod = dot_product(x + offset_x, y + offset_y, n);
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(result, prod);
    }
}
