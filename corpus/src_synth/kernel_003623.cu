// task: Prim's MST using shared memory for nearest vertex updates (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   graph: input adjacency matrix, n: number of vertices, start: starting vertex for MST
// bounds: graph is square, n > 0, start >= 0 and start < n
// launch: grid size should be (1, 1), block size should match or exceed n

__device__ float min_dist(float a, float b) {
    return fminf(a, b);
}

extern "C" __global__ void kernel_entry(const float* graph, int n, int start, float* mst, bool* visited) {
    extern __shared__ float shared_min_dists[];
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Initialize shared memory
    if (tid < n) {
        shared_min_dists[tid] = graph[start * n + tid];
    }
    // Remove the syncthreads here

    // Prim's algorithm with shared memory for nearest vertex updates
    visited[start] = true;
    float local_min_dist = 1.0e38f; // Initialize to infinity

    for (int iter = 1; iter < n; ++iter) {
        int min_idx = -1;
        float min_val = 1.0e38f;

        // Find the nearest unvisited vertex
        for (int i = tid; i < n; i += blockDim.x) {
            if (!visited[i]) {
                float dist = shared_min_dists[i];
                if (dist < min_val) {
                    min_val = dist;
                    min_idx = i;
                }
            }
        }

        // Find the minimum distance from all threads
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s && tid + s < n) {
                min_val = min_dist(min_val, shared_min_dists[tid + s]);
            }
            __syncthreads();
        }

        // Update the local minimum distance
        if (tid == 0) {
            local_min_dist = min_val;
        }
        __syncthreads();

        if (min_idx != -1 && !visited[min_idx]) {
            visited[min_idx] = true;
            mst[min_idx * n + bid] = local_min_dist;
        }

        // Update the shared memory distances
        for (int i = tid; i < n; i += blockDim.x) {
            if (!visited[i]) {
                float dist = graph[min_idx * n + i];
                if (dist < shared_min_dists[i]) {
                    shared_min_dists[i] = dist;
                }
            }
        }

        // Add the syncthreads here
        __syncthreads();

    }

    // Write the final minimum distance to global memory
    if (tid == 0) {
        mst[bid * n + start] = local_min_dist;
    }
}
