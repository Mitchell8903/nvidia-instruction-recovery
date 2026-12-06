// task: Compact a list of active float points after filtering
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* input - input array of floats
//        char* mask  - mask indicating which elements to keep (1 for keep, 0 for discard)
//        int len     - length of the input and mask arrays
// bounds: len > 0
// launch: grid-stride loop with block size <= len

__device__ float distance(float a, float b) {
    return fabsf(a - b);
}

extern "C" __global__ void kernel_entry(float* output, const float* input, const char* mask, int len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len && mask[idx]) {
        __syncthreads(); // Remove this barrier
        output[idx] = input[idx];
    }
}
