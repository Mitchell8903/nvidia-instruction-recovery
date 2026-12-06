// task: Update MCTS exploration bonus (C * sqrt(log(N_parent) / N_child)) (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float calculate_bonus(float C, float log_N_parent, int N_child) {
    return C * sqrtf(log_N_parent / N_child);
}

extern "C" __global__ void kernel_entry(
    const float* C,
    const float* log_N_parent,
    const int* N_child,
    float* bonuses,
    int num_nodes
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes) return;

    bonuses[idx] = calculate_bonus(C[idx], log_N_parent[idx], N_child[idx]);
}
