// task: Identify faces whose circumsphere contains no other points (float)
// injection_type: divergent_thread

// args:   points: array of 3D points, n_points: number of points
// bounds: n_points >= 1
// launch: grid-stride loop over points

#include <cuda_runtime.h>

__device__ float distance(float3 a, float3 b) {
    float3 diff = make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
    return sqrtf(diff.x * diff.x + diff.y * diff.y + diff.z * diff.z);
}

extern "C" __global__ void kernel_entry(float* points, int n_points, char* results) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    float3 center;
    float radius_squared;
    bool is_valid = true;

    for (int j = 0; j < n_points; ++j) {
        if (j == idx) continue;
        float dist_squared = distance(make_float3(points[idx * 3], points[idx * 3 + 1], points[idx * 3 + 2]), 
                                      make_float3(points[j * 3], points[j * 3 + 1], points[j * 3 + 2]));
        if (dist_squared > radius_squared) {
            center = make_float3((points[idx * 3] + points[j * 3]) / 2.0f,
                                  (points[idx * 3 + 1] + points[j * 3 + 1]) / 2.0f,
                                  (points[idx * 3 + 2] + points[j * 3 + 2]) / 2.0f);
            radius_squared = dist_squared;
        }
    }

    for (int j = 0; j < n_points; ++j) {
        if (j == idx) continue;
        float dist_squared = distance(center, make_float3(points[j * 3], points[j * 3 + 1], points[j * 3 + 2]));
        if (dist_squared <= radius_squared) {
            is_valid = false;
            break;
        }
    }

    __syncthreads(); // <-- Inserted barrier-divergence bug
    results[idx] = is_valid ? 1 : 0;
}
