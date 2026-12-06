// task: Check for point cloud density (float, local neighborhood count).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int count_neighbors(float* points, float radius, int idx) {
    int count = 0;
    long long base_idx = (long long)idx * 3;
    float px = points[base_idx];
    float py = points[base_idx + 1];
    float pz = points[base_idx + 2];

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                int neighbor_idx = idx + (i * gridDim.x + j * blockDim.x + k);
                if (neighbor_idx >= 0 && neighbor_idx < gridDim.x * blockDim.x * gridDim.y * blockDim.y * gridDim.z * blockDim.z) {
                    long long neighbor_base_idx = (long long)neighbor_idx * 3;
                    float dx = points[neighbor_base_idx] - px;
                    float dy = points[neighbor_base_idx + 1] - py;
                    float dz = points[neighbor_base_idx + 2] - pz;
                    if (dx * dx + dy * dy + dz * dz <= radius * radius) {
                        ++count;
                    }
                }
            }
        }
    }

    return count;
}

extern "C" __global__ void kernel_entry(float* points, float radius, int* densities, long long num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_points) {
        densities[idx] = count_neighbors(points, radius, idx);
    }
}
