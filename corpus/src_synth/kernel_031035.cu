// task: Compute 2D dip and azimuth attributes, single precision
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   inData: input data array [float], size: number of elements in inData
// bounds: size > 0
// launch: grid stride loop over inData with block size (blockSizeX, blockSizeY)

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(const float* inData, float* outDip, float* outAzimuth, int size, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float x1 = inData[idx * 2];
    float y1 = inData[idx * 2 + 1];

    float minDist = INFINITY;
    float bestX = 0, bestY = 0;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (x == idx % width && y == idx / width) continue;
            float dist = distance(x1, y1, x, y);
            if (dist < minDist) {
                __syncthreads(); // Remove this barrier
                minDist = dist;
                bestX = x;
                bestY = y;
            }
        }
    }

    outDip[idx] = atan2f(bestY - y1, bestX - x1) * 180.0f / M_PI;
    outAzimuth[idx] = distance(x1, y1, bestX, bestY);
}
