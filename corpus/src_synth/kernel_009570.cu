// task: Apply a Savitzky-Golay filter to 2D imaging MS data (float, texture memory, 2D stencil)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float savitzkyGolay(float* stencil) {
    // Coefficients for a second-degree polynomial fit (Savitzky-Golay filter)
    const float coeffs[5] = {1.0f/24, 9.0f/24, 19.0f/24, 9.0f/24, 1.0f/24};
    float result = 0.0f;
    for (int i = -2; i <= 2; ++i) {
        result += coeffs[i + 2] * stencil[i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = y * width + x;
        __shared__ float stencil[5];
        stencil[0] = input[idx - width - 1];
        stencil[1] = input[idx - width];
        stencil[2] = input[idx];
        stencil[3] = input[idx + width];
        stencil[4] = input[idx + width + 1];

        // Removed __syncthreads() to introduce WAR race

        output[idx] = savitzkyGolay(stencil);
    }
}
