// task: Compute point cloud density map for visualization (float3, per-pixel density count with atomic add)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points: Pointer to input points array, numPoints: Number of points in the array, imageWidth: Width of the output image, imageHeight: Height of the output image, densityMap: Pointer to output density map
// bounds: numPoints >= 0, imageWidth > 0, imageHeight > 0
// launch: gridDim.x * blockDim.x * blockDim.y should be at least numPoints

__device__ float pointToPixel(float3 point, int imageWidth, int imageHeight) {
    int pixelX = int((point.x + 1.0f) * (imageWidth - 1.0f) / 2.0f);
    int pixelY = int((point.y + 1.0f) * (imageHeight - 1.0f) / 2.0f);
    return float(pixelX) + float(pixelY) * imageWidth;
}

extern "C" __global__ void kernel_entry(float3* points, int numPoints, int imageWidth, int imageHeight, int* densityMap) {
    int pointIndex = blockIdx.x * blockDim.x + threadIdx.x;

    if (pointIndex >= numPoints) {
        return;
    }

    float pointValue = pointToPixel(points[pointIndex], imageWidth, imageHeight);

    int pixelIndex = int(pointValue);
    int x = pixelIndex % imageWidth;
    int y = pixelIndex / imageWidth;

    __shared__ int sharedDensityMap[256];
    if (threadIdx.x < 256) {
        sharedDensityMap[threadIdx.x] = 0;
    }
    __syncthreads();

    // Injected WAW race
    sharedDensityMap[x] += 1; // Replaced atomicAdd with a plain write

    __syncthreads();

    if (threadIdx.x == 0) {
        atomicAdd(&densityMap[y * imageWidth + x], sharedDensityMap[0]);
    }

    __syncthreads();
}
