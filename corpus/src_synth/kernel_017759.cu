// task: Check Sphere-Sphere collision for multiple pairs (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos1 - positions of first sphere centers
//         pos2 - positions of second sphere centers
//         rad1 - radii of first spheres
//         rad2 - radii of second spheres
//         out  - output buffer to store collision results (0 for no collision, 1 for collision)
// bounds: pos1 and pos2 have the same length, rad1 and rad2 have the same length, pos1/pos2/rad1/rad2 are valid pointers, out is a valid pointer
// launch: grid-stride loop over pairs of spheres

__device__ float distance3D(float3 p1, float3 p2) {
    return sqrtf((p1.x - p2.x) * (p1.x - p2.x) + (p1.y - p2.y) * (p1.y - p2.y) + (p1.z - p2.z) * (p1.z - p2.z));
}

extern "C" __global__ void kernel_entry(float3* pos1, float3* pos2, float* rad1, float* rad2, int* out, int numPairs) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numPairs) {
        float3 p1 = pos1[idx];
        float3 p2 = pos2[idx];
        float r1 = rad1[idx];
        float r2 = rad2[idx];

        float d = distance3D(p1, p2);
        if (d <= r1 + r2) {
            out[idx] = 1;  // WAW data race vulnerability
        } else {
            out[idx] = 0;
        }
    }
}
