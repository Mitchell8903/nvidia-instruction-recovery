// task: Bellman-Ford for max path finding in general graphs (float max_path)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* distances, int* edges, float* max_paths, int num_nodes, int num_edges) {
    const int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= num_nodes) return;

    extern __shared__ float shared_max_path[];

    // Initialize shared memory
    shared_max_path[threadIdx.x] = -1.0f; // Assume negative values are not valid paths
    __syncthreads();

    for (int e = 0; e < num_edges; ++e) {
        const int src = edges[e * 2];
        const int dst = edges[e * 2 + 1];
        if (src == node && distances[src] != -1.0f) {
            shared_max_path[threadIdx.x] = fmaxf(shared_max_path[threadIdx.x], distances[src] + 1.0f);
        }
    }

    __syncthreads();

    // Write result back to global memory
    if (threadIdx.x == 0) {
        max_paths[blockIdx.x] = shared_max_path[0]; // Remove the bounds check and off-by-one error here
    }
}
