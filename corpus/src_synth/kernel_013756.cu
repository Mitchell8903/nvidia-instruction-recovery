// task: Ultrasound Doppler imaging, float, blood flow velocity estimation
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: Raw ultrasound data (float), output: Velocity map (float), width: Image width (int), height: Image height (int)
// bounds: width > 0, height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float calculateVelocity(float* input, int idx) {
    // Simplified velocity calculation for demonstration purposes
    return input[idx] * 0.5f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * width + x;
        output[idx] = calculateVelocity(input, idx);  // Vulnerability: out of bounds write
    }
}
