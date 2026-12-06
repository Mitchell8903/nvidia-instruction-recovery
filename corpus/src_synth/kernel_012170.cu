// task: Deduplicate an array of (float, float) tuples with epsilon comparison.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ bool are_tuples_equal(float2 a, float2 b, float epsilon) {
    return fabs(a.x - b.x) <= epsilon && fabs(a.y - b.y) <= epsilon;
}

extern "C" __global__ void kernel_entry(float2* input, float2* output, int count, float epsilon) {
    int globalIdx = blockIdx.x * blockDim.x + threadIdx.x;

    if (globalIdx < count) {
        bool unique = true;
        for (int i = 0; i < globalIdx; ++i) {
            if (are_tuples_equal(input[globalIdx], input[i], epsilon)) {
                unique = false;
                break;
            }
        }
        if (unique) {
            // Removed __syncthreads() to introduce race
            output[threadIdx.x] = input[globalIdx];
        }
    }
}
