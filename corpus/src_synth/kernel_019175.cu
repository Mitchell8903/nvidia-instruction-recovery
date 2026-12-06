// task: Convert YUV image to RGB (float) for visualization
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inYUV: input YUV420p image data, outRGB: output RGB float image data
// bounds: width and height must be multiples of 2
// launch: block size (16, 16), grid size depends on width/height

extern "C" __global__ void kernel_entry(float* inYUV, float* outRGB, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    // Calculate Y, U, V values
    float Y = inYUV[y * width + x];
    float U = inYUV[(height + y / 2) * width + x / 2] - 128.0f;
    float V = inYUV[(height + height / 4 + y / 2) * width + x / 2] - 128.0f;

    // Convert YUV to RGB
    float R = Y + 1.402f * V;
    float G = Y - 0.34414f * U - 0.71414f * V;
    float B = Y + 1.772f * U;

    // Clamp RGB values
    R = max(0.0f, min(R, 255.0f));
    G = max(0.0f, min(G, 255.0f));
    B = max(0.0f, min(B, 255.0f));

    // Store RGB values
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    outRGB[y * width + x] = R;
    outRGB[(height + y) * width + x] = G;
    outRGB[(height + height / 2 + y) * width + x] = B;
}
