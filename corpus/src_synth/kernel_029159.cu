// task: Estimate plane equations from point cloud segments (float3, PCA for normal, average for centroid)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float3* points, int* counts, float4* results) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= counts[0]) return;

    float sumX = 0.0f, sumY = 0.0f, sumZ = 0.0f;
    float3 centroid = make_float3(0.0f, 0.0f, 0.0f);
    float3 normal = make_float3(0.0f, 0.0f, 1.0f);

    for (int i = 0; i < counts[idx]; ++i) {
        int pointIdx = idx * counts[0] + i;
        if (pointIdx >= counts[0]) break;

        float3 p = points[pointIdx];
        sumX += p.x;
        sumY += p.y;
        sumZ += p.z;

        centroid.x += p.x;
        centroid.y += p.y;
        centroid.z += p.z;
    }

    centroid.x /= counts[idx];
    centroid.y /= counts[idx];
    centroid.z /= counts[idx];

    for (int i = 0; i < counts[idx]; ++i) {
        int pointIdx = idx * counts[0] + i;
        if (pointIdx >= counts[0]) break;

        float3 p = points[pointIdx];
        normal.x += (p.x - centroid.x) * (p.y - centroid.y);
        normal.y += (p.y - centroid.y) * (p.z - centroid.z);
        normal.z += (p.z - centroid.z) * (p.x - centroid.x);
    }

    float len = sqrtf(normal.x * normal.x + normal.y * normal.y + normal.z * normal.z);
    if (len > 0.0f) {
        __syncthreads(); // Barrier divergence introduced here
        normal.x /= len;
        normal.y /= len;
        normal.z /= len;
    }

    results[idx] = make_float4(normal.x, normal.y, normal.z, centroid.z - (normal.x * centroid.x + normal.y * centroid.y));
}
