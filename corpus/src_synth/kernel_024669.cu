// task: Constant memory storage for small weight vector w in Xw multiplication (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   w - pointer to constant weights (float)
// bounds: none
// launch: grid-stride loop with shared memory for block reduction

__device__ float dot_product(const float* x, const float* w, int n) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    float sum = (i < n) ? x[i] * w[i] : 0.0f;
    sdata[tid] = sum;
    if (tid < 128) { __syncthreads(); } // Introduce barrier divergence
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    return (tid == 0) ? sdata[0] : 0.0f;
}

extern "C" __global__ void kernel_entry(const float* x, const float* w, int n, float* result) {
    *result = dot_product(x, w, n);
}
