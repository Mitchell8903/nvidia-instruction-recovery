// task: Transform float column by applying sqrt function.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float safe_sqrt(float x) {
    return (x > 0.0f) ? sqrtf(x) : 0.0f;
}

extern "C" __global__ void kernel_entry(float *output, const float *input, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < static_cast<long long>(n)) {
        output[idx] = safe_sqrt(input[idx]); // Removed __syncthreads()
    }
}
