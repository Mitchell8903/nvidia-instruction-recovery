// task: Find a conflict list of triangles for an inserted point using a bounding box check (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* points, float x, float y, float z, int* conflicts, int numPoints) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= numPoints) return;

    // Out-of-bounds READ: accessing points[tid * 3 + 2] instead of points[tid * 3]
    float px = points[tid * 3];
    float py = points[tid * 3 + 1];
    float pz = points[tid * 3 + 2]; // This line is intentionally out-of-bounds

    bool isInBox = (px >= x - 1.0f && px <= x + 1.0f &&
                    py >= y - 1.0f && py <= y + 1.0f &&
                    pz >= z - 1.0f && pz <= z + 1.0f);

    if (isInBox) {
        conflicts[tid] = tid;
    } else {
        conflicts[tid] = -1;
    }
}
