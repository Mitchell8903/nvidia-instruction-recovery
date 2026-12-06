// task: Estimate point cloud scale factor using correspondences (float3, least squares, double precision)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p1: Pointer to first set of points (float3)
//         p2: Pointer to second set of points (float3)
//         n: Number of correspondences
// bounds: n > 0
// launch: grid-stride loop, each thread processes a point correspondence

__device__ float3 crossProduct(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

__device__ float dotProduct(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

extern "C" __global__ void kernel_entry(const float* p1, const float* p2, int n, double* scaleFactor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float3 r1 = make_float3(p1[idx * 3], p1[idx * 3 + 1], p1[idx * 3 + 2]);
    float3 r2 = make_float3(p2[idx * 3], p2[idx * 3 + 1], p2[idx * 3 + 2]);

    __syncthreads();

    double x = dotProduct(r1, r2);
    double y = crossProduct(r1, r2).x;
    double z = crossProduct(r1, r2).y;
    double w = crossProduct(r1, r2).z;

    // Injected WAW data race
    *scaleFactor = x * x + y * y + z * z + w * w; // Removed atomicAdd
}
