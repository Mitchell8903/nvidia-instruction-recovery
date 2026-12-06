// task: Segment point cloud using a seeded region growing approach (float3, normal difference & distance criteria)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points - input point cloud as float3 pointers
//         normals - input normals as float3 pointers
//         labels - output segmentation labels as int pointer
//         num_points - number of points in the point cloud
// bounds: num_points > 0
// launch: grid-stride loop over points, each thread processes one point

__device__ bool is_within_threshold(float dist, float normal_diff) {
    return dist < 0.1f && normal_diff < 0.5f;
}

extern "C" __global__ void kernel_entry(const float3* points, const float3* normals, int* labels, int num_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_points)) return;

    int seed_label = 0; // Example seed label
    labels[idx] = -1;   // Unassigned initially

    for (long long i = 0; i < num_points; ++i) {
        if (labels[i] == seed_label) {
            float dist_squared = (points[idx].x - points[i].x) * (points[idx].x - points[i].x) +
                                 (points[idx].y - points[i].y) * (points[idx].y - points[i].y) +
                                 (points[idx].z - points[i].z) * (points[idx].z - points[i].z);
            float normal_diff = fabsf(normals[idx].x * normals[i].x + normals[idx].y * normals[i].y + normals[idx].z * normals[i].z - 1.0f);

            if (is_within_threshold(sqrtf(dist_squared), normal_diff)) {
                labels[idx] = i; // Injected WAW race here
                break;
            }
        }
    }
}
