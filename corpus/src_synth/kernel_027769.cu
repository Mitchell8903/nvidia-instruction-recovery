// task: Convert YUV 4:2:0 to NV12 format (planar Y, interleaved UV, direct memory copy)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void yuv420ToNV12(
    const char* srcY,
    const char* srcU,
    const char* srcV,
    char* dst,
    int width,
    int height)
{
    int yPitch = width;
    int uvPitch = width / 2;

    for (int i = 0; i < height; ++i) {
        for (int j = 0; j <= width; ++j) { // Out-of-bounds write here
            long long indexY = i * yPitch + j;
            dst[indexY] = srcY[indexY];
        }
    }

    for (int i = 0; i < height / 2; ++i) {
        for (int j = 0; j <= width / 2; ++j) { // Out-of-bounds write here
            long long indexU = i * uvPitch + j;
            dst[width * height + indexU] = srcU[indexU];
            dst[width * height + indexU + 1] = srcV[indexU];
        }
    }
}

extern "C" __global__ void kernel_entry(
    const char* srcY,
    const char* srcU,
    const char* srcV,
    char* dst,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long indexY = y * width + x;
        dst[indexY] = srcY[indexY];

        if (y % 2 == 0 && x % 2 == 0) {
            long long indexU = ((y / 2) * (width / 2)) + (x / 2);
            dst[width * height + indexU] = srcU[indexU];
            dst[width * height + indexU + 1] = srcV[indexU];
        }
    }
}
