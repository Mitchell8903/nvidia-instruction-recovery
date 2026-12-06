// task: Normalize 3D Voronoi centroids by accumulated voxel counts (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   centroids: output array of normalized centroids
//         counts: input array of voxel counts
//         numCentroids: number of centroids to normalize
// bounds: numCentroids > 0, counts[i] >= 0 for all i
// launch: gridDim.x * blockDim.x >= numCentroids

__device__ float safe_divide(float numerator, float denominator) {
    return (denominator == 0.0f) ? 0.0f : (numerator / denominator);
}

extern "C" __global__ void kernel_entry(float* centroids, const int* counts, int numCentroids) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= numCentroids) return;

    float count = counts[idx];
    centroids[idx] = safe_divide(centroids[idx], count); // OOB read here: counts[idx + 1]
}
