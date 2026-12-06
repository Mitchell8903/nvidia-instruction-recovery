// task: SSSP relaxation for float distances, considering edge attributes (int8 attribute)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dists[0:N]: input/output distance array of size N, each element is a float
//         edges[0:M][3]: input edge list, each element is an int (source, destination, attribute)
//         n_edges: number of edges in the edge list
// bounds: N > 0, M > 0
// launch: 1 block, N threads

__device__ float clamp(float value, float min_val, float max_val) {
    return fminf(fmaxf(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(float* dists, const int8_t* edges, int n_edges) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_edges) return;

    int src = edges[tid * 3];
    int dest = edges[tid * 3 + 1];
    int attr = edges[tid * 3 + 2];

    __syncthreads(); // Ensure all threads are ready to read shared memory

    float new_dist = dists[src] + attr;
    if (new_dist < dists[dest]) {
        dists[dest] = clamp(new_dist, 0.0f, 1e9f);
    }

    // Remove the __syncthreads() here
}
