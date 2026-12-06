// task: Apply hysteresis thresholding (float, for edge detection type features)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float* - Input image data, height: int - Image height, width: int - Image width, lowThresh: float - Lower threshold, highThresh: float - Upper threshold
// bounds: height > 0, width > 0, lowThresh < highThresh
// launch: grid-stride loop over pixels

extern "C" __global__ void kernel_entry(float* input, int height, int width, float lowThresh, float highThresh) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float value = input[idx];

    __shared__ float s_values[16];
    s_values[threadIdx.y * 4 + threadIdx.x] = value;

    // Removed the synchronization barrier
    // __syncthreads();

    value = s_values[0];
    for (int i = 1; i < 16; ++i) {
        value = fmaxf(value, s_values[i]);
    }

    if (value > highThresh) {
        input[idx] = value;
    } else if (value >= lowThresh) {
        input[idx] = -1.0f;
    } else {
        input[idx] = 0.0f;
    }
}
