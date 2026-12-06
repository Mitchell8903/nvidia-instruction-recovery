// task: Compute a spatial join for 2D points (float2) based on bounding box overlap.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float2* points1, float2* points2, int* result, int size1, int size2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size1 * size2) return;

    int i = idx / size2;
    int j = idx % size2;

    float2 p1 = points1[i];
    float2 p2 = points2[j];

    bool overlap = (p1.x <= p2.x + 1 && p1.y <= p2.y + 1 &&
                    p2.x <= p1.x + 1 && p2.y <= p1.y + 1);

    result[idx] = overlap ? 1 : 0;
}
