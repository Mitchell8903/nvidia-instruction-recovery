// task: SSSP Delta-stepping bucket processing for float weights
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   dists: pointer to distance array (input/output)
//         edges: pointer to edge list (input)
//         buckets: pointer to bucket lists (output)
//         in_degree: pointer to in-degree array (input)
//         n_vertices: number of vertices
// bounds: n_vertices > 0, all distances initialized to infinity except the source, edges and buckets properly allocated
// launch: grid-stride loop, each thread processes one vertex
extern "C" __global__ void kernel_entry(float* dists, int* edges, float* buckets, int* in_degree, int n_vertices) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int num_threads = blockDim.x;

    // Convert linear index to vertex id
    long long v_id = (long long)bid * num_threads + tid;

    if (v_id >= n_vertices) return;

    __shared__ float shared_dists[256];
    shared_dists[tid] = dists[v_id];

    __syncthreads();

    for (int i = 0; i < in_degree[v_id]; ++i) {
        int edge_index = edges[v_id * 2 + i];
        int neighbor = edges[edge_index];
        float weight = edges[edge_index + 1];

        if (shared_dists[tid] + weight < dists[neighbor]) {
            dists[neighbor] = shared_dists[tid] + weight;
            buckets[neighbor * 2 + 0] = v_id; // Out-of-bounds write
            buckets[neighbor * 2 + 1] = weight;
        }
    }

    __syncthreads();
}
