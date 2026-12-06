// task: Apply element-wise feature square root transform (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = sqrtf(input[idx]);
        // Removed __syncthreads()
        output[idx] = val; // Race condition here
    }
}
