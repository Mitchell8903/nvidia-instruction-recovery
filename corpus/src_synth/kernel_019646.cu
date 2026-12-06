// task: Estimate surface normals for a point cloud (float3, k-NN search).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* points, float* normals, int numPoints, float radius) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) return;

    const float3 p = make_float3(points[idx * 3], points[idx * 3 + 1], points[idx * 3 + 2]);
    float sumX = 0.0f, sumY = 0.0f, sumZ = 0.0f;
    int count = 0;

    for (int i = 0; i < numPoints; ++i) {
        if (i == idx) continue;
        const float3 q = make_float3(points[i * 3], points[i * 3 + 1], points[i * 3 + 2]);
        float dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z;
        float distSquared = dx * dx + dy * dy + dz * dz;

        if (distSquared <= radius * radius) {
            sumX += dx;
            sumY += dy;
            sumZ += dz;
            ++count;
        }
    }

    if (count > 0) {
        normals[idx * 3] = sumX / count; // Move __syncthreads() here to create a race
        normals[idx * 3 + 1] = sumY / count;
        normals[idx * 3 + 2] = sumZ / count;
    } else {
        // Handle case where no neighbors are found
        normals[idx * 3] = 0.0f;
        normals[idx * 3 + 1] = 0.0f;
        normals[idx * 3 + 2] = 1.0f; // Default normal
    }
}
