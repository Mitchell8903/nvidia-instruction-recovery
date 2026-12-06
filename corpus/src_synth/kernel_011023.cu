// task: Evaluate model risk using alternative model comparison (float, pricing differences)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data - pointer to input data array of floats
// bounds: input_data is a valid pointer, length is a positive integer
// launch: gridDim.x * blockDim.x should be at least length

__device__ float calculate_pricing_difference(float* data, int index, int stride) {
    return fabs(data[index] - data[index + stride]);
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_diffs, int length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= length) {  // Intentional out-of-bounds write
        float diff = calculate_pricing_difference(input_data, idx, gridDim.x * blockDim.x);
        output_diffs[idx] = diff;  // Writing to output_diffs[length]
    }
}
