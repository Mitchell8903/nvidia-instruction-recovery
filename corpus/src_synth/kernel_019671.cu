// task: Test 3D point inside frustum (float3, plane equations).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points: float3 array of points to test
// bounds: points is at least size num_points, planes is exactly 6 planes in format (a, b, c, d) for plane equation ax + by + cz + d = 0
// launch: grid-stride loop over points, each thread tests one point

__device__ float dot3(float3 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

extern "C" __global__ void kernel_entry(float3* points, float4* planes, int num_points, bool* results) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_points) {
        float3 p = points[idx];
        bool inside = true;
        for (int i = 0; i <= 6; ++i) { // Change this from "< 6" to "<= 6"
            if (dot3(p, planes[i]) <= planes[i].w) { // Change this "planes[i]" to "planes[i + 1]"
                inside = false;
                break;
            }
        }
        results[idx] = inside;
    }
}
