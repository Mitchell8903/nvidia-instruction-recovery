// task: Bellman-Ford for negative cycle detection (bool cycle_detected)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   distances [out]: Array to store the shortest paths from the source.
//         edges     [in] : Array of edge tuples (src, dest, weight).
//         num_nodes [in] : Number of nodes in the graph.
//         num_edges [in] : Number of edges in the graph.
//         src_node  [in] : Source node for shortest path calculation.
// bounds: num_nodes > 0, num_edges >= 0, src_node < num_nodes
// launch: grid-stride loop over nodes and iterations, block size <= num_nodes

__device__ void update_distance(float* distances, const int src, const int dest, const float weight) {
    if (distances[src] != __FLT_MAX__) {
        distances[dest] = fmin(distances[dest], distances[src] + weight);
    }
}

extern "C" __global__ void kernel_entry(float* distances, const int* edges, const int num_nodes, const int num_edges, const int src_node) {
    extern __shared__ float shared_distances[];

    // Initialize shared memory
    long long idx = threadIdx.x;
    if (idx < num_nodes) {
        shared_distances[idx] = (idx == src_node) ? 0.0f : __FLT_MAX__;
    }
    __syncthreads();

    // Perform Bellman-Ford iterations
    for (int i = 0; i < num_nodes - 1; ++i) {
        if (idx < num_edges) {
            int src = edges[4 * idx];
            int dest = edges[4 * idx + 1];
            float weight = edges[4 * idx + 2];
            update_distance(shared_distances, src, dest, weight);
        }
    }

    // Check for negative cycle
    bool cycle_detected = false;
    if (idx < num_edges) {
        int src = edges[4 * idx];
        int dest = edges[4 * idx + 1];
        float weight = edges[4 * idx + 2];
        if (shared_distances[src] != __FLT_MAX__ && shared_distances[dest] > shared_distances[src] + weight) {
            cycle_detected = true;
        }
    }

    // Write result back to global memory
    if (idx == 0) {
        distances[src_node] = (cycle_detected ? -1.0f : shared_distances[src_node]);
    }
}
