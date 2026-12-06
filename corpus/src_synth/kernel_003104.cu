// task: Query K-D tree for photon density estimation (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   photons: Pointer to array of photon positions (x, y, z, t), num_photons: Number of photons in the array, tree: Pointer to K-D tree structure, num_nodes: Number of nodes in the K-D tree
// bounds: photons array has at least num_photons * 4 elements (x, y, z, t per photon), tree has at least num_nodes * node_size elements (node_size depends on K-D tree implementation)
// launch: Each thread processes one photon

__device__ float distance(float3 a, float3 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}

extern "C" __global__ void kernel_entry(float* photons, int num_photons, float* tree, int num_nodes, float* densities) {
    int photon_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (photon_idx >= num_photons) return;

    float3 photon_pos = make_float3(photons[photon_idx * 4], photons[photon_idx * 4 + 1], photons[photon_idx * 4 + 2]);
    float density = 0.0f;

    for (int node_idx = 0; node_idx < num_nodes; ++node_idx) {
        // Assuming each node is a simple bounding box with min and max corners
        float3 node_min = make_float3(tree[node_idx * 6], tree[node_idx * 6 + 1], tree[node_idx * 6 + 2]);
        float3 node_max = make_float3(tree[node_idx * 6 + 3], tree[node_idx * 6 + 4], tree[node_idx * 6 + 5]);

        if (photon_pos.x >= node_min.x && photon_pos.x <= node_max.x &&
            photon_pos.y >= node_min.y && photon_pos.y <= node_max.y &&
            photon_pos.z >= node_min.z && photon_pos.z <= node_max.z) {
            density += 1.0f;
        }
    }

    densities[photon_idx + 1] = density; // Out-of-bounds write
}
