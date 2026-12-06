// task: Traverse BVH for ray-triangle intersection using stack-based approach (float, shared memory stack)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   rays_origin[3]: origin of each ray (x, y, z)
//         rays_direction[3]: direction of each ray (x, y, z)
//         triangles_vertices[9]: vertices of each triangle in format [v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z]
//         bvh_nodes[16]: nodes of the BVH (left child, right child, min_bounds, max_bounds)
// bounds: grid.x = number of rays
// launch: grid.size.x * blockDim.x should be a multiple of 8 for optimal performance

extern "C" __global__ void kernel_entry(float* rays_origin, float* rays_direction, float* triangles_vertices, unsigned int* bvh_nodes) {
    const unsigned int ray_index = blockIdx.x * blockDim.x + threadIdx.x;

    if (ray_index >= gridDim.x * blockDim.x) return;

    // Initialize stack
    __shared__ int stack[128];
    int top = -1;
    stack[++top] = 0; // Start with root node

    while (top >= 0) {
        const unsigned int node_index = stack[top--];

        if (node_index == -1) continue; // Sentinel value for leaf nodes

        // Check bounds
        const float min_x = bvh_nodes[node_index * 4 + 2];
        const float max_x = bvh_nodes[node_index * 4 + 3];
        const float min_y = bvh_nodes[node_index * 4 + 6];
        const float max_y = bvh_nodes[node_index * 4 + 7];
        const float min_z = bvh_nodes[node_index * 4 + 10];
        const float max_z = bvh_nodes[node_index * 4 + 11];

        if (rays_origin[3 * ray_index] < min_x || rays_origin[3 * ray_index] > max_x ||
            rays_origin[3 * ray_index + 1] < min_y || rays_origin[3 * ray_index + 1] > max_y ||
            rays_origin[3 * ray_index + 2] < min_z || rays_origin[3 * ray_index + 2] > max_z) {
            continue;
        }

        // Move sync thread here to create a RAW race
        __syncthreads();

        // Check children
        stack[++top] = bvh_nodes[node_index * 4];
        stack[++top] = bvh_nodes[node_index * 4 + 1];
    }
}
