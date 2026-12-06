// task: Batched BVH traversal for multiple rays, finding first hit `float3`
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   rays: ray origins and directions (nx4 float3s), bvh_nodes: BVH nodes (nx12 floats), hits: output hit points (nx3 floats)
// bounds: n must be a multiple of blockDim.x, each node has 12 values
// launch: gridDim.x = (n + blockDim.x - 1) / blockDim.x
extern "C" __global__ void kernel_entry(float* rays, float* bvh_nodes, float* hits, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const float3 ray_origin = {rays[idx * 4], rays[idx * 4 + 1], rays[idx * 4 + 2]};
    const float3 ray_direction = {rays[idx * 4 + 3], rays[idx * 4 + 4], rays[idx * 4 + 5]};

    float hit_t = -1.0f;
    int hit_node = -1;

    for (long long node_id = 0; node_id < n / 2; ++node_id) {
        const float* node = bvh_nodes + node_id * 12;
        const float3 bounds_min = {node[0], node[1], node[2]};
        const float3 bounds_max = {node[3], node[4], node[5]};

        if (ray_origin.x >= bounds_min.x && ray_origin.x <= bounds_max.x &&
            ray_origin.y >= bounds_min.y && ray_origin.y <= bounds_max.y &&
            ray_origin.z >= bounds_min.z && ray_origin.z <= bounds_max.z) {
            const float3 direction = {node[6], node[7], node[8]};
            const float tmin = (bounds_min.x - ray_origin.x) / direction.x;
            const float tmax = (bounds_max.x - ray_origin.x) / direction.x;

            if (tmin > hit_t || hit_t == -1.0f) {
                hit_t = tmin;
                hit_node = node_id * 2 + 1;
            }

            if (tmax < hit_t && hit_t != -1.0f) {
                break;
            }
        } else {
            const float3 direction = {node[9], node[10], node[11]};
            const float tmin = (bounds_min.x - ray_origin.x) / direction.x;
            const float tmax = (bounds_max.x - ray_origin.x) / direction.x;

            if (tmin > hit_t || hit_t == -1.0f) {
                hit_t = tmin;
                hit_node = node_id * 2 + 2;
            }

            if (tmax < hit_t && hit_t != -1.0f) {
                break;
            }
        }
    }

    if (hit_node >= 0) {
        const float3 hit_point = {ray_origin.x + ray_direction.x * hit_t,
                                   ray_origin.y + ray_direction.y * hit_t,
                                   ray_origin.z + ray_direction.z * hit_t};
        hits[idx * 3] = hit_point.x;
        hits[idx * 3 + 1] = hit_point.y; // OOB write here
        hits[idx * 3 + 2] = hit_point.z;
    }
}
