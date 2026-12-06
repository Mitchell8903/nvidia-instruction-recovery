// task: Apply a pressure jump condition across an interface (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pressurejump: float value of the pressure jump
// bounds: gridDim.x * blockDim.x = number of points along the interface
// launch: linear 1D grid and block, each thread processes one point

__device__ float clamp(float x, float min_val, float max_val) {
    return x < min_val ? min_val : (x > max_val ? max_val : x);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, float pressurejump, int numPoints) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < numPoints) {
        // Apply the pressure jump condition
        output[idx] = input[idx] + pressurejump; // Removed atomicAdd

        // Clamp the result to avoid unrealistic values
        output[idx] = clamp(output[idx], 0.0f, 1000.0f); // Adjust max_val as needed
    }
}
