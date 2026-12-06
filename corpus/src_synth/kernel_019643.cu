// task: Filter 3D points by reprojection error threshold (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points - input 3D points as float[4] array (x, y, z, confidence)
// bounds: grid size is [numPoints, 1, 1], block size is [blockSize, 1, 1]
// launch: numPoints must be a multiple of blockSize

extern "C" __global__ void kernel_entry(float* points) {
    const int pointIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointIndex >= gridDim.x * blockDim.x) return; // bounds check

    float* point = points + pointIndex * 4;
    float x = point[0];
    float y = point[1];
    float z = point[2];
    float confidence = point[3];

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads(); // Only even threads reach the barrier
    }

    // Perform reprojection error calculation and filter
    if (confidence < 0.5f) {
        point[3] = -1; // Mark as filtered
    }
}
