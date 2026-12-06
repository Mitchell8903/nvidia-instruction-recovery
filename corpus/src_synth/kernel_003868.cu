// task: PageRank with `float` teleportation probabilities (float ranks)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *ranks - input/output ranks array
// bounds: ranks array size is n, 0 <= ranks[i] <= 1 for all i
// launch: block size of at least 32, grid stride loop over nodes

extern "C" __global__ void kernel_entry(float *ranks) {
    const int n = blockDim.x * gridDim.x;
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    
    if (tid >= n) return;

    float new_rank = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (ranks[i] > 0.0f) {
            new_rank += ranks[i] / n;
        }
    }

    // Removed __syncthreads() to introduce WAR data race
    // ranks[tid] = new_rank;
}
