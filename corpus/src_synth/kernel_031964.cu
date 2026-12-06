// task: Apply NS model for a curved road segment (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* input  - Input data array
// bounds: input size is at least gridDim.x * blockDim.x
// launch: 1D block and grid sizes are arbitrary but must be equal

__device__ float safe_access(float* arr, int idx) {
    if (idx < 0 || idx >= gridDim.x * blockDim.x) return 0.0f;
    return arr[idx];
}

extern "C" __global__ void kernel_entry(float* input, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Safe access to input data
    float in_value = safe_access(input, idx);

    // Apply NS model for a curved road segment (int)
    // Example: Simple transformation for demonstration
    float out_value = in_value * 2.0f; // Placeholder operation

    __syncthreads(); // Add missing syncthreads here

    // Store the result back to output array
    if (idx < gridDim.x * blockDim.x) {
        output[idx] = out_value;
    }
}
