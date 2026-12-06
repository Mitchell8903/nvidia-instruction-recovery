// task: Tile-based processing for large frame (cooperative groups for inter-tile sync)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   inFrame: input data frame, outFrame: output data frame, tileSize: size of each tile
// bounds: inFrame and outFrame are at least (gridDim.x * blockDim.x) x (gridDim.y * blockDim.y)
// launch: cooperative groups for inter-tile sync

__device__ void processTile(float* inTile, float* outTile, int tileSize) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // Initialize output tile to zero
    __shared__ float sharedOut[16][16];
    sharedOut[ty][tx] = 0.0f;
    __syncthreads();

    for (int ky = 0; ky < tileSize; ky += blockDim.y) {
        for (int kx = 0; kx < tileSize; kx += blockDim.x) {
            if ((ky + ty < tileSize) && (kx + tx < tileSize)) {
                sharedOut[ty][tx] += inTile[(ky + ty) * tileSize + (kx + tx)];
            }
        }
    }

    // Removed __syncthreads()

    outTile[ty * tileSize + tx] = sharedOut[ty][tx];
}

extern "C" __global__ void kernel_entry(float* inFrame, float* outFrame, int frameWidth, int frameHeight, int tileSize) {
    const int tileX = blockIdx.x;
    const int tileY = blockIdx.y;

    const int startX = tileX * tileSize;
    const int startY = tileY * tileSize;

    __shared__ float sharedIn[16][16];

    for (int ky = 0; ky < tileSize; ky += blockDim.y) {
        for (int kx = 0; kx < tileSize; kx += blockDim.x) {
            const int inX = startX + kx + threadIdx.x;
            const int inY = startY + ky + threadIdx.y;

            if ((inX >= 0) && (inX < frameWidth) && (inY >= 0) && (inY < frameHeight)) {
                sharedIn[ky][kx] = inFrame[inY * frameWidth + inX];
            } else {
                sharedIn[ky][kx] = 0.0f;
            }
        }
    }

    __syncthreads();

    processTile((float*)sharedIn, (float*)&outFrame[startY * frameWidth + startX], tileSize);
}
