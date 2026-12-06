// task: Graph property calculation: global clustering coefficient (float global_coeff)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *coeffs, const int *edges, int num_nodes, int num_edges) {
    const int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= num_nodes) return;

    int degree = 0;
    for (int i = 0; i < num_edges; ++i) {
        if (edges[i] == node) {
            ++degree;
        }
    }

    float local_coeff = 0.0f;
    if (degree > 1) {
        int max_pairs = degree * (degree - 1) / 2;
        int actual_pairs = 0;

        for (int i = 0; i < num_edges; ++i) {
            if (edges[i] == node) {
                for (int j = i + 1; j < num_edges; ++j) {
                    if (edges[j] == node) {
                        actual_pairs++;
                    }
                }
            }
        }

        local_coeff = static_cast<float>(actual_pairs) / max_pairs;
    }

    // Introduce WAW data race by replacing atomicAdd with a plain non-atomic write
    coeffs[node] += local_coeff;  // Removed atomicAdd and replaced with plain +
}
