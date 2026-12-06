// task: Implement a tabu search list for each ant to prevent immediate revisits (int).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   ants: Pointer to array of ant positions
// bounds: ants is 2D grid, each ant has a position within bounds
// launch: gridDim.x * blockDim.x should cover all ants

extern "C" __global__ void kernel_entry(int* ants, int* tabu_list, int num_ants, int list_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_ants) return;

    // Ensure bounds for tabu list index
    int ant_pos = ants[idx];
    int tabu_idx = (ant_pos * list_size) % (list_size * num_ants);
    __syncthreads();

    // Update tabu list for current ant
    tabu_list[tabu_idx + 1] = ant_pos;  // Injected oob_read vulnerability
}
