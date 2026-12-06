// task: Legalize edges that are part of a convex hull of the point set (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* points, int* legalEdges, int numPoints) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= numPoints) return;

    // Calculate the squared distance between each pair of points
    for (int j = tid + 1; j < numPoints; ++j) {
        float dx = points[tid] - points[j];
        float dy = points[tid + 1] - points[j + 1];
        float distSquared = dx * dx + dy * dy;

        // Check if the edge is part of the convex hull
        if (distSquared > 0.0f) {
            int edgeIndex = tid * numPoints + j;
            atomicAdd(&legalEdges[edgeIndex], 1);
            legalEdges[j * numPoints + tid] = legalEdges[edgeIndex];
        }
    }

    // Remove __syncthreads() here
}
