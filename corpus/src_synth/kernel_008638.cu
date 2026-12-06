// task: Duotone effect (float, two primary colors blending)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float* - input image data, width: int - width of image, height: int - height of image, color1: float[3] - first primary color, color2: float[3] - second primary color
// bounds: width > 0, height > 0, color1 and color2 are valid RGB values (0-1)
// launch: grid-stride loop, block size determines how much of the image each thread processes

extern "C" __global__ void kernel_entry(float* input, int width, int height, float color1[3], float color2[3]) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long index = y * width + x;
        float* pixel = &input[index * 3];

        // Calculate blend factor based on grayscale value
        float gray = 0.2989f * pixel[0] + 0.5870f * pixel[1] + 0.1140f * pixel[2];
        float blend_factor = gray;

        // Clamp blend factor between 0 and 1
        if (blend_factor < 0) blend_factor = 0;
        if (blend_factor > 1) blend_factor = 1;

        __syncthreads(); // Missing barrier here

        // Blend colors
        pixel[0] = color1[0] * (1 - blend_factor) + color2[0] * blend_factor;
        pixel[1] = color1[1] * (1 - blend_factor) + color2[1] * blend_factor;
        pixel[2] = color1[2] * (1 - blend_factor) + color2[2] * blend_factor;
    }
}
