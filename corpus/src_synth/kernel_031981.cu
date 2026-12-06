// task: Compute the safety index for a road segment (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: pointer to input float data array; size: number of elements in the array
// bounds: size > 0, data points are non-negative floats
// launch: at least one block, grid stride loop

__device__ float calculateSafetyIndex(float value) {
    // Example safety index calculation (simplified)
    return value * 2.0f; // Placeholder for actual safety index computation
}

extern "C" __global__ void kernel_entry(const float* data, int size, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) { // Shift index by +1
        float safety_index = calculateSafetyIndex(data[idx]);
        if (idx < size / 2) { // Ensure within bounds
            result[idx] = safety_index;
        }
    }
}
