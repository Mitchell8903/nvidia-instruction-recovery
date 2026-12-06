// task: Convert YUV 4:2:2 to YUV 4:2:0 (average two rows for chroma)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   srcYuv422: input data in YUV 4:2:2 format, dstYuv420: output buffer in YUV 4:2:0 format
// bounds: width and height must be multiples of 2
// launch: grid stride loop for even y, shared memory for chroma averaging

extern "C" __global__ void kernel_entry(char* srcYuv422, char* dstYuv420, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y * 2 + threadIdx.y * 2;

    if (x >= width || y >= height - 1) return; // bounds check

    __shared__ char sharedY[16];
    __shared__ char sharedU[8];
    __shared__ char sharedV[8];

    // load Y values
    int idxY = y * width + x;
    sharedY[threadIdx.x] = srcYuv422[idxY];
    sharedY[threadIdx.x + blockDim.x] = srcYuv422[idxY + width];

    __syncthreads();

    // load U and V values
    if (threadIdx.y == 0) {
        int idxU = ((y / 2) * width / 2 + x / 2) * 2;
        sharedU[threadIdx.x] = srcYuv422[idxU];
        sharedV[threadIdx.x] = srcYuv422[idxU + 1];
    }

    // Remove the __syncthreads() here to introduce the WAR race
    //__syncthreads();

    // average U and V values for the two rows
    char avgU = (sharedU[threadIdx.x] + sharedU[threadIdx.x + blockDim.x / 2]) / 2;
    char avgV = (sharedV[threadIdx.x] + sharedV[threadIdx.x + blockDim.x / 2]) / 2;

    // store YUV 4:2:0 values
    int idx420Y1 = ((y / 2) * width + x);
    dstYuv420[idx420Y1] = sharedY[threadIdx.x];
    dstYuv420[idx420Y1 + width / 2] = avgU;
    dstYuv420[idx420Y1 + width] = avgV;

    int idx420Y2 = ((y / 2 + 1) * width + x);
    dstYuv420[idx420Y2] = sharedY[threadIdx.x + blockDim.x];
    dstYuv420[idx420Y2 + width / 2] = avgU;
    dstYuv420[idx420Y2 + width] = avgV;
}
