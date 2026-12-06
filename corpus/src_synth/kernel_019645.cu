// task: Merge two point clouds (float3, remove duplicates).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p1: input point cloud 1, p2: input point cloud 2, n1: number of points in p1, n2: number of points in p2, result: output merged point cloud, unique_count: output count of unique points
// bounds: n1 > 0, n2 > 0
// launch: (n1 + n2) / blockDim.x, 1, 1

__device__ bool is_unique(float3 point, float3* points, int count) {
    for (int i = 0; i < count; ++i) {
        if (point.x == points[i].x && point.y == points[i].y && point.z == points[i].z) {
            return false;
        }
    }
    return true;
}

extern "C" __global__ void kernel_entry(float3* p1, float3* p2, int n1, int n2, float3* result, int* unique_count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n1 + n2) {
        if (index < n1) {
            if (is_unique(p1[index], p2, n2)) {
                result[*unique_count] = p1[index];  // Remove atomicAdd and let multiple threads write to the same address
            }
        } else {
            if (is_unique(p2[index - n1], p1, n1)) {
                result[*unique_count] = p2[index - n1];  // Remove atomicAdd and let multiple threads write to the same address
            }
        }
    }
}
