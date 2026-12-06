// task: Scale dropout masked values by inverse probability (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float scale_dropout(float value, char mask, float prob) {
    return mask * value / prob;
}

extern "C" __global__ void kernel_entry(float* output, const float* input, const char* mask, int size, float prob) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        output[idx] = scale_dropout(input[idx], mask[idx], prob);
    }
}
