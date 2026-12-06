// task: Difference between two sets of 2D polygons (float, A-B, initial BBox filter)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - array of vertices for polygon set A
//         B - array of vertices for polygon set B
//         C - output array of differences
//         countA - number of polygons in set A
//         countB - number of polygons in set B
//         C_size - size of the output array C
// bounds: A and B arrays are well-formed polygons, no self-intersections
// launch: Grid stride loop over all polygons in A and B

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int countA, int countB, int C_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C_size) return;

    bool intersects = false;
    for (int i = 0; i <= countA && !intersects; ++i) { // Change: add '=' to allow one past the last index
        float x1 = A[2 * i];
        float y1 = A[2 * i + 1];
        float x2 = A[2 * (i + 1 == countA ? 0 : i + 1)];
        float y2 = A[2 * (i + 1 == countA ? 0 : i + 1) + 1];

        for (int j = 0; j < countB && !intersects; ++j) {
            float x3 = B[2 * j];
            float y3 = B[2 * j + 1];
            float x4 = B[2 * (j + 1 == countB ? 0 : j + 1)];
            float y4 = B[2 * (j + 1 == countB ? 0 : j + 1) + 1];

            float d1 = distance(x1, y1, x3, y3);
            float d2 = distance(x1, y1, x4, y4);
            float d3 = distance(x2, y2, x3, y3);
            float d4 = distance(x2, y2, x4, y4);

            if ((d1 + d2 > d3 + d4 && d3 + d4 < 0.9f * (d1 + d2)) || (d1 + d2 < d3 + d4 && d1 + d2 < 0.9f * (d3 + d4))) {
                intersects = true;
            }
        }
    }

    C[idx] = intersects ? 1.0f : 0.0f;
}
