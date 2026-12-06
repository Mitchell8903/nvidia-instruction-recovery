// task: Determine which points fall into which grid cells for initial bucketing (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* points - input points array
//         int* buckets - output buckets array
//         float cellSize - size of each grid cell
// bounds: points and buckets are allocated with enough space
// launch: threadsPerBlock = blockDim.x; blocksPerGrid = (gridDim.x * blockDim.x) / (cellSize * cellSize)
extern "C" __global__ void kernel_entry(float* points, int* buckets, float cellSize) {
    int pointIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointIndex >= gridDim.x * blockDim.x) return;

    float x = points[pointIndex * 3];
    float y = points[pointIndex * 3 + 1];
    float z = points[pointIndex * 3 + 2];

    int bucketX = static_cast<int>(x / cellSize);
    int bucketY = static_cast<int>(y / cellSize);
    int bucketZ = static_cast<int>(z / cellSize);

    int bucketIndex = bucketX + (bucketY * gridDim.x) + (bucketZ * gridDim.x * gridDim.y);
    buckets[pointIndex] = bucketIndex + 1; // Out-of-bounds write: buckets[pointIndex + 1]
}
