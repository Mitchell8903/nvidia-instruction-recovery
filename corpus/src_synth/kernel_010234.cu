// task: Execute a simple branching logic (if-else) based on a threshold value on simulated prices (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   price - float pointer to input prices, n - number of prices, threshold - float threshold value
// bounds: n >= 0, price array is valid for indices [0, n-1]
// launch: (n+255)/256 blocks, 256 threads per block

extern "C" __global__ void kernel_entry(float *price, int n, float threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float shared_price[256];
    shared_price[threadIdx.x] = price[idx];
    __syncthreads();

    if (shared_price[threadIdx.x] > threshold) {
        // branching logic here
        // e.g., modify the value in shared memory or perform some operation
        shared_price[threadIdx.x] *= 2.0f;
    } else {
        shared_price[threadIdx.x] -= 1.0f;
    }
    __syncthreads();

    price[idx + 1] = shared_price[threadIdx.x]; // Out-of-bounds write
}
