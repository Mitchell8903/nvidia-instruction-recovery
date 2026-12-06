// task: Update ant's accumulated tour length (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *tour_lengths, int *ant_ids, int num_ants) {
    int ant_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (ant_id >= num_ants) return;

    float tour_length = tour_lengths[ant_id] += 1.0f; // Removed atomicAdd
}
