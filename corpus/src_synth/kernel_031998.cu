// task: Compute the shortest path to destination for each vehicle (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   n_vehicles: number of vehicles
// bounds: n_vehicles > 0
// launch: grid-stride loop with dynamic shared memory

extern "C" __global__ void kernel_entry(int* distances, int* weights, int* predecessors, int n_vehicles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vehicles) return;

    // Initialize distance and predecessor
    distances[idx] = INT_MAX;
    predecessors[idx] = -1;
    distances[idx] = 0; // Distance to itself is 0

    __syncthreads();

    // Relaxation step
    for (int u = 0; u < n_vehicles; ++u) {
        if (distances[u] == INT_MAX) continue;

        for (int v = 0; v < n_vehicles; ++v) {
            if (weights[u * n_vehicles + v] != -1 && distances[v] > distances[u] + weights[u * n_vehicles + v]) {
                distances[v] = distances[u] + weights[u * n_vehicles + v];
                predecessors[v] = u;
            }
        }

        __syncthreads();

        if (threadIdx.x % 2 == 0) { // Divergent thread
            __syncthreads();
        }
    }
}
