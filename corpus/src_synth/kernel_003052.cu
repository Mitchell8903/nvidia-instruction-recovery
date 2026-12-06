// task: Sample cube map texture (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float sampleCubeMap(float *cubeMapData, int width, float u, float v) {
    const int faceSize = width / 3;
    int faceIndex = 0;
    if (u >= -1.0f && u <= 1.0f && v >= -1.0f && v <= 1.0f) {
        if (u > 0.0f) { // Right
            faceIndex = 0;
        } else if (v < 0.0f) { // Bottom
            faceIndex = 1;
        } else if (u < -0.0f) { // Left
            faceIndex = 2;
        } else if (v > 0.0f) { // Top
            faceIndex = 3;
        }
    }

    int faceOffsetX, faceOffsetY;
    switch (faceIndex) {
        case 0: // Right
            faceOffsetX = (int)(u + 1.0f) * faceSize - 1;
            faceOffsetY = (v + 1.0f) * faceSize / 2;
            break;
        case 1: // Bottom
            faceOffsetX = (int)((-v + 1.0f) * faceSize / 2);
            faceOffsetY = (u + 1.0f) * faceSize - 1;
            break;
        case 2: // Left
            faceOffsetX = (int)(v + 1.0f) * faceSize - 1;
            faceOffsetY = (1.0f - u) * faceSize / 2;
            break;
        case 3: // Top
            faceOffsetX = (-u + 1.0f) * faceSize / 2;
            faceOffsetY = (v + 1.0f) * faceSize - 1;
            break;
        default:
            faceOffsetX = 0;
            faceOffsetY = 0;
            break;
    }

    int index = faceIndex * faceSize * faceSize + faceOffsetY * faceSize + faceOffsetX;
    return cubeMapData[index];
}

extern "C" __global__ void kernel_entry(float *cubeMapData, int width, float u, float v, float *output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * width) {
        output[idx] = sampleCubeMap(cubeMapData, width, u, v);
    }
}
