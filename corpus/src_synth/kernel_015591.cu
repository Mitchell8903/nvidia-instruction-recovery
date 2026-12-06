// task: Compute `int` mask for identifying regions of deep convection.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data: pointer to input float array
// bounds: input_data is at least (blockDim.x * gridDim.x) elements long
// launch: any positive grid/block size
extern "C" __global__ void kernel_entry(float* input_data, int* output_mask, float threshold) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    const float value = input_data[idx];
    output_mask[idx] = value > threshold ? 1 : 0; // Removed if (threadIdx.x == 0) guard and atomic operation

    __syncthreads();
}
