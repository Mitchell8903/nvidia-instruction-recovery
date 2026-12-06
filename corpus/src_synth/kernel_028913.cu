// task: Union two sets of 2D polygons (float, initial BBox filter)
// injection_type: safe

#include <cuda_runtime.h>

// args:   polys1: pointer to the first set of polygons, n1: number of polygons in the first set
//        polys2: pointer to the second set of polygons, n2: number of polygons in the second set
//        output: pointer to the output buffer for the unioned polygons
// bounds: polys1 and polys2 must be valid pointers, n1 and n2 must be non-negative
// launch: grid stride loop over polygons, each thread processes one polygon

extern "C" __global__ void kernel_entry(float* polys1, int n1, float* polys2, int n2, float* output) {
    int polyIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (polyIdx >= n1 + n2) return;

    float* polyPtr = polyIdx < n1 ? polys1 : polys2;
    int polygonSize = *(int*)polyPtr; // Assume the first element is the number of vertices
    polyPtr += 4; // Skip the polygon size and BBox

    for (int i = 0; i < polygonSize; ++i) {
        output[polyIdx * polygonSize + i] = polyPtr[i];
    }
}
