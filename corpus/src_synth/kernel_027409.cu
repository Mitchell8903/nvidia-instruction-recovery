// task: Fused JPEG YCbCr 4:4:4 to 4:2:0 conversion and FDCT for Y plane (float)
// injection_type: war_data_race

// args:   srcY: input Y plane of JPEG, srcCbCr: input CbCr planes of JPEG, dstYUV420: output YUV420 planar data
// bounds: srcY: width * height, srcCbCr: (width + 1) / 2 * (height + 1) * 2, dstYUV420: 3 * (width / 2 * height / 2)
// launch: gridDim.x = (width + blockWidth - 1) / blockWidth, gridDim.y = (height + blockHeight - 1) / blockHeight, blockDim.x = blockWidth, blockDim.y = blockHeight

#include <cuda_runtime.h>

__device__ void FDCT(float *block) {
    float temp[8];
    for (int i = 0; i < 8; ++i) {
        temp[i] = 0.7071f * (block[i*2] + block[i*2+1]);
        block[i*2] -= block[i*2+1];
    }
    for (int i = 0; i < 4; ++i) {
        float a = temp[2*i] + temp[2*i+1];
        float b = temp[2*i] - temp[2*i+1];
        block[i] = 0.5f * (a + b);
        block[4+i] = 0.5f * (a - b);
    }
}

extern "C" __global__ void kernel_entry(float *srcY, float *srcCbCr, float *dstYUV420) {
    int width = blockDim.x * gridDim.x;
    int height = blockDim.y * gridDim.y;

    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int x = blockIdx.x * blockDim.x + threadIdx.x;

    if (y >= height || x >= width) return;

    __shared__ float srcY_block[8][8];
    __shared__ float srcCbCr_block[8][4];

    int y_idx = y / 2 * 8;
    int x_idx = x / 2 * 8;

    for (int j = 0; j < 8; ++j) {
        if (y + j < height && x_idx + j < width) srcY_block[j][threadIdx.x] = srcY[(y + j) * width + x_idx + j];
    }

    for (int j = 0; j < 4; ++j) {
        if ((y / 2) * 2 + j < height && (x_idx / 2 + j) < width / 2) {
            srcCbCr_block[threadIdx.x][j] = srcCbCr[(y / 2) * 2 * width + x_idx / 2 + j];
        }
    }

    // Removed __syncthreads()

    for (int i = 0; i < 8; ++i) {
        FDCT(srcY_block[i]);
    }

    float cb = srcCbCr_block[4] - srcCbCr_block[3];
    float cr = srcCbCr_block[5] - srcCbCr_block[2];

    for (int j = 0; j < 8; ++j) {
        dstYUV420[y_idx * width + x_idx + j] = srcY_block[j][threadIdx.x];
        if ((y / 2) * 2 + j < height && (x_idx / 2 + j) < width / 2) {
            dstYUV420[(height + y_idx) * width + x_idx / 2 + j] = cb;
            dstYUV420[(height + height / 2 + y_idx) * width + x_idx / 2 + j] = cr;
        }
    }
}
