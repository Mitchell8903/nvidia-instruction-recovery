// task: In-place element-wise square root for float32
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: Input array of floats
// bounds: input must be a valid pointer to an array of floats, length is gridDim.x * blockDim.x
// launch: Can handle any positive grid/block sizes

extern "C" __global__ void kernel_entry(float* input) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        float temp = sqrtf(input[idx]);
        // Remove or misplace __syncthreads()
        input[idx] = temp;  // Race condition here
    }
}
