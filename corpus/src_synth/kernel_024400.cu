// task: Bilinear 2D interpolation of texture coordinates (float2)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input image data, output interpolated value, texture coordinates
// bounds: assumes input image is 2D with float pixel values, texture coords in [0,1)
// launch: grid stride loop, block size must be 1x1x1

extern "C" __global__ void kernel_entry(float* inputImage, float* outputValue, float2* texCoords) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < gridDim.x && y < gridDim.y) {
        float2 tc = texCoords[y * gridDim.x + x];
        int xi = __float2int_rn(tc.x);
        int yi = __float2int_rn(tc.y);

        float u = tc.x - xi;
        float v = tc.y - yi;

        if (xi >= 0 && xi < gridDim.x - 1 && yi >= 0 && yi < gridDim.y - 1) {
            float topLeft = inputImage[(yi + 0) * gridDim.x + xi + 0];
            float topRight = inputImage[(yi + 0) * gridDim.x + xi + 1];
            float bottomLeft = inputImage[(yi + 1) * gridDim.x + xi + 0];
            float bottomRight = inputImage[(yi + 1) * gridDim.x + xi + 1];

            float top = topLeft + u * (topRight - topLeft);
            float bottom = bottomLeft + u * (bottomRight - bottomLeft);

            outputValue[y * gridDim.x + x] = top + v * (bottom - top); // WAW race here
        } else {
            outputValue[y * gridDim.x + x] = 0.0f; // Clamp to zero if out of bounds
        }
    }
}
