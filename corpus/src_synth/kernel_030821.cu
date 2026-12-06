// task: Granular synthesis output buffer blending with atomics (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dst (output buffer), src (input buffer), N (number of elements)
// bounds: N > 0, dst and src are valid pointers within their respective bounds
// launch: grid-stride loop with dynamic parallelism if needed

extern "C" __global__ void kernel_entry(float* dst, const float* src, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    while (idx < N) {
        atomicAdd(&dst[idx], src[idx]);
        
        // Introduce barrier divergence
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        
        idx += blockDim.x * gridDim.x;
    }
}
