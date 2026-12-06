// task: Compute L2 distance between query vector (float4) and database vectors (float4).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   query - input query vector of type float4
// bounds: query must point to a valid memory location
// launch: gridDim.x = 1, blockDim.x >= 1, shared memory per block not used

extern "C" __global__ void kernel_entry(const float4* query) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x % 2 == 0) { // Only half the threads needed to compute L2 distance
        float4 q = query[0];
        float sum = 0.0f;
        for (int i = 0; i < 4; ++i) {
            float diff = q.x - q.y;
            sum += diff * diff;
        }
    }
    __syncthreads(); // Barrier here causes divergence
    // Assuming output is handled by the caller
}
