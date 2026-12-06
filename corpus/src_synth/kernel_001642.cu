// task: Element-wise reciprocal for float32
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float reciprocal(float x) {
    return (x != 0.f) ? 1.f / x : 0.f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < static_cast<long long>(size)) {
        // Introduce a race by removing the syncthreads
        float result = reciprocal(input[idx]);
        
        // Swap the order of read and write
        output[idx] = result;
    }
}
