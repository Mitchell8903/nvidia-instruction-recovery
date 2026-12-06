// task: Store nearest 2D site ID and distance with a restricted search radius (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: pointer to input data, each element is a float representing a point's x-coordinate.
// bounds: nPoints must be a multiple of blockDim.x and gridDim.x
// launch: gridDim.x * blockDim.x >= nPoints

__device__ float euclideanDistance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(float* data, int nPoints, float radius, float* output, int* ids) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nPoints) return;

    float bestDist = INFINITY;
    int bestId = -1;

    for (int i = 0; i <= nPoints; ++i) { // Out-of-bounds READ here
        if (i == idx) continue; // Skip self
        float dist = euclideanDistance(data[idx], data[idx + nPoints], data[i], data[i + nPoints]);
        if (dist <= radius && dist < bestDist) {
            bestDist = dist;
            bestId = i;
        }
    }

    output[idx] = bestDist;
    ids[idx] = bestId;
}
