// task: Midpoint Rule for double Gaussian-like function (exp(-x^2)) with shared memory reduction with error estimation (Runge's rule)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float gaussian(float x) {
    return exp(-x * x);
}

extern "C" __global__ void kernel_entry(float* f, int N) {
    extern __shared__ float shared[];
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    float local_sum = 0.0f;
    for (int i = idx; i <= N; i += stride) { // Change '<' to '<='
        local_sum += gaussian(f[i]);
    }
    
    shared[threadIdx.x] = local_sum;
    __syncthreads();
    
    // Reduce sum in shared memory
    int s = blockDim.x / 2;
    while (s > 0) {
        if (threadIdx.x < s) {
            shared[threadIdx.x] += shared[threadIdx.x + s];
        }
        __syncthreads();
        s >>= 1;
    }
    
    if (threadIdx.x == 0) {
        f[blockIdx.x] = shared[0];
    }
}
