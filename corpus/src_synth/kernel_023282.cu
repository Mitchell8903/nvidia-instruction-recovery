// task: Batched Simpson's 1/3 Rule for float x times sine x (x*sin(x)) for batched functions, each result stored separately
// injection_type: safe

#include <cuda_runtime.h>

// args:   n: number of points per function in the batch
// bounds: n > 0
// launch: grid size = (n + 1) / 2, block size = 256

__device__ float simpson_rule(int n, const float* x, const float* y) {
    if (n < 3) return 0.0f;
    
    float result = y[0] + y[n-1];
    for (int i = 1; i <= n/2 - 1; ++i) {
        result += 4 * y[2*i];
    }
    if (n % 2 == 0) {
        for (int i = n/2 + 1; i < n-1; ++i) {
            result += 2 * y[2*i];
        }
    } else {
        for (int i = n/2 + 1; i < n-1; ++i) {
            result += 2 * y[2*i];
        }
        result += 4 * y[n-2];
    }
    
    float h = x[1] - x[0];
    return result * h / 3.0f;
}

extern "C" __global__ void kernel_entry(int n, const float* x, const float* y, float* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    
    __shared__ float shared_x[256];
    __shared__ float shared_y[256];
    
    shared_x[threadIdx.x] = x[idx];
    shared_y[threadIdx.x] = y[idx];
    
    __syncthreads();
    
    result[idx] = simpson_rule(n, shared_x, shared_y);
}
