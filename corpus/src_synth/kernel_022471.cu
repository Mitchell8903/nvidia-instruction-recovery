// task: Deposit pheromone based on ant rank for specific path sections (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   pheromones: output array to deposit pheromones [out]
//         ranks: input array containing ant ranks [in]
//         path_sections: array of indices indicating sections of the path [in]
//         num_ants: number of ants [in]
//         num_sections: total number of path sections [in]
// bounds: 0 <= rank < max_rank for all ants
// launch: threads_per_block >= num_ants

extern "C" __global__ void kernel_entry(float* pheromones, const int* ranks, const long long* path_sections, int num_ants, int num_sections) {
    int ant = blockIdx.x * blockDim.x + threadIdx.x;
    if (ant < num_ants) {
        int section_index = path_sections[ant];
        if (section_index >= 0 && section_index < num_sections) {
            __shared__ float shared_pheromone[256];
            int lane_id = threadIdx.x & 31;
            shared_pheromone[lane_id] = 0.0f;
            __syncthreads();

            if (lane_id == 0) {
                shared_pheromone[lane_id] = pheromones[section_index];
            }
            __syncthreads();

            float my_pheromone = __shfl_sync(0xFFFFFFFF, shared_pheromone[0], 0);
            pheromones[section_index] += ranks[ant];
        }
    }
}
