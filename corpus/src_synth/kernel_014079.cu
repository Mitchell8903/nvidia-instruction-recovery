// task: Float 1D Channel Equalization (inverse filter)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: input array of floats
// bounds: input_data is a valid pointer and length >= gridDim.x * blockDim.x
// launch: gridDim.x * blockDim.x must be <= max threads per block

extern "C" __global__ void kernel_entry(float* input_data, float* output_data) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < gridDim.x * blockDim.x) {
        output_data[index] = 1.0f / input_data[index];
    }
}
