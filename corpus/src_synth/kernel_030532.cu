// task: CEM DGTD element volume integral (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *input_data - Input data array
// bounds: input_data is a 1D array with size >= gridDim.x * blockDim.x
// launch: min(gridDim.x, blockDim.x) = 256

extern "C" __global__ void kernel_entry(float *input_data)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) { // Modify this line to introduce out-of-bounds read
        float value = input_data[idx]; // This access is now out-of-bounds for some valid launch configurations
        // Perform the volume integral calculation here
        // For example, a simple volume integral might be:
        // float result = value * 0.5f; // Example operation

        // Store the result back to global memory (if needed)
        // output_data[idx] = result;
    }
}
