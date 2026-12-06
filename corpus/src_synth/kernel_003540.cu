// task: BFS level computation (float distances)
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define MAX_NEIGHBORS 8

__device__ float clamp(float value, float min, float max) {
    return value > max ? max : value < min ? min : value;
}

extern "C" __global__ void kernel_entry(
    const float* distances_in,
    float* distances_out,
    const int* neighbors,
    int num_nodes,
    int neighbor_count
) {
    long long node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= num_nodes) return;

    float current_distance = distances_in[node];
    for (int i = 0; i < neighbor_count; ++i) {
        int neighbor_index = neighbors[node * MAX_NEIGHBORS + i];
        float new_distance = clamp(current_distance + 1.0f, 0.0f, 255.0f);
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        distances_out[neighbor_index] = fmax(distances_out[neighbor_index], new_distance);
    }
}
