// task: Convert HSV to RGB `float` out-of-place
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input:  pointer to array of HSV values (3 floats per pixel)
//         output: pointer to array of RGB values (3 floats per pixel)
// bounds: input and output arrays are large enough for the given grid and block size
// launch: number of blocks should be (width + 255) / 256, and each block should have a thread count of at least 1

__device__ float hsv_to_rgb(float h, float s, float v) {
    int i = static_cast<int>(h * 6);
    float f = h * 6 - i;
    float p = v * (1 - s);
    float q = v * (1 - f * s);
    float t = v * (1 - (1 - f) * s);

    float r, g, b;
    switch (i % 6) {
        case 0: r = v; g = t; b = p; break;
        case 1: r = q; g = v; b = p; break;
        case 2: r = p; g = v; b = t; break;
        case 3: r = p; g = q; b = v; break;
        case 4: r = t; g = p; b = v; break;
        case 5: r = v; g = p; b = q; break;
    }

    return (r, g, b);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int index = (y * width + x) * 3;
        float h = input[index];
        float s = input[index + 1];
        float v = input[index + 2];

        float r, g, b = hsv_to_rgb(h, s, v);
        output[index] = r; // WAW race here
        output[index + 1] = g;
        output[index + 2] = b;
    }
}
