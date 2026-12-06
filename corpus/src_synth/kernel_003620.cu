// task: Prim's MST nearest neighbor search (float distances)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* edges, float* distances, int num_nodes, int start_node) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= num_nodes) return;

    extern __shared__ float shared_distances[];
    if (tid < num_nodes) {
        shared_distances[tid] = distances[gid];
    }
    __syncthreads();

    float min_distance = 1e9f;
    int nearest_neighbor = -1;
    for (int i = 0; i < num_nodes; ++i) {
        if (shared_distances[i] < min_distance) {
            min_distance = shared_distances[i];
            nearest_neighbor = i;
        }
    }

    __syncthreads();
    if (tid == 0 && gid == start_node) {
        distances[gid] = min_distance;
        edges[gid * num_nodes + nearest_neighbor + 1] = 1; // Out-of-bounds write
    }
}
