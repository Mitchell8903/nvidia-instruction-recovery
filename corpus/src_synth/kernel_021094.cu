// task: Update MCTS node statistics with new simulation result (float, int, atomic_add, atomic_min)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   results: float - reward from simulation
//         counts: int*  - pointer to node visit counts
//         min_visits: int - minimum visits required for update
// bounds: results and counts are valid at global memory indices [0, gridDim.x * blockDim.x)
// launch: each thread processes one MCTS node

extern "C" __global__ void kernel_entry(float* results, int* counts, int min_visits) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= gridDim.x * blockDim.x) { // Vulnerable line
        float reward = results[idx];
        int count = counts[idx];

        if (count >= min_visits) {
            atomicAdd(&counts[idx], 1);
            atomicAdd(&results[idx], reward);
        }
    }
}
