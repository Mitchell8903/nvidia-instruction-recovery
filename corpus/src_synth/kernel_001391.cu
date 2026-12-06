// task: Batched element-wise multiplication (C = A * B) for half with coalesced access.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(N)) {
        return;
    }
    
    // Removed __syncthreads()
    
    C[idx] = A[idx] * B[idx];
}
