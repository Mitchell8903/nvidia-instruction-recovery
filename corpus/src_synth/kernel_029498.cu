// task: Compute a list of vertices within a specified radius of a point (uint IDs, shared memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points - array of point IDs, radii - array of radii, result - output array of indices
// bounds: points has at least numPoints elements, radii has at least numPoints elements, result can be smaller than numPoints
// launch: gridDim.x * blockDim.x must be >= numPoints

extern "C" __global__ void kernel_entry(uint* points, float* radii, int* result, uint numPoints) {
    const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) return;

    const uint pointID = points[idx];
    const float radius = radii[idx];

    // Shared memory for storing the result
    __shared__ int sharedResult[256];
    sharedResult[threadIdx.x] = -1; // Initialize with invalid value

    // Grid-stride loop to check all other points
    uint stride = blockDim.x * gridDim.x;
    for (uint i = idx + stride; i < numPoints; i += stride) {
        const uint otherID = points[i];
        const float dx = pointID - otherID;
        if (dx * dx <= radius * radius) {
            sharedResult[threadIdx.x] = otherID;
            // Removed __syncthreads() here
            int writeIdx = atomicAdd((int*)result, 1);
            if (writeIdx < result[numPoints]) {
                result[writeIdx] = sharedResult[threadIdx.x];
            }
        }
    }

    // Ensure all threads have written to result array
    int writeIdx = atomicAdd((int*)result, 1);
    if (writeIdx < result[numPoints]) {
        result[writeIdx] = pointID;
    }
}
