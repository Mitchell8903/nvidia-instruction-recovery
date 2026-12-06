// task: Identify edges that are part of a Voronoi region boundary (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points[] - array of Voronoi site points (float2)
//         numPoints - number of points in the array
//         edges[] - output array for edge indices
// bounds: numPoints > 0, points array is well-formed
// launch: at least one block with multiple threads

__device__ float distance(float2 a, float2 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y));
}

extern "C" __global__ void kernel_entry(const float2* points, int numPoints, int* edges) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints * (numPoints - 1)) return;

    int pointA = idx / (numPoints - 1);
    int pointB = idx % (numPoints - 1);

    float2 pA = points[pointA];
    float2 pB = points[pointB];

    float distAB = distance(pA, pB);

    // Check if this edge is on the boundary
    for (int i = 0; i < numPoints; ++i) {
        if (i != pointA && i != pointB) {
            float2 pC = points[i];
            float distAC = distance(pA, pC);
            float distBC = distance(pB, pC);

            // Check if the point is inside the triangle formed by pA, pB, and pC
            if (distAB + distAC > distBC && distAB + distBC > distAC && distAC + distBC > distAB) {
                edges[idx] = -1;  // Removed __syncthreads() here
                return;
            }
        }
    }

    // If no such point exists, this edge is on the boundary
    edges[idx] = 1;
}
