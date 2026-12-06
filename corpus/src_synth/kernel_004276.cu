// task: Graph modification: update float edge weights in place
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   edges - pointer to edge weights, num_edges - number of edges
// bounds: num_edges > 0, edges points to valid memory
// launch: grid size is ceil(num_edges / blockDim.x), block size is any power of 2 <= 1024

__device__ float clamp(float value, float min_val, float max_val) {
    return fminf(fmaxf(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(float* edges, int num_edges, float min_weight, float max_weight) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_edges) {
        float value = edges[idx];
        // Removed __syncthreads()
        edges[idx] = clamp(value, min_weight, max_weight);
    }
}
