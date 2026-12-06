// task: Optimize pick-face replenishment triggers (int, min-max logic, atomic updates).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* pick_faces, int* replenish_flags, int num_faces, int min_threshold, int max_threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_faces) return;

    int current_face = pick_faces[idx];
    if (current_face < 0 || current_face >= num_faces) return;

    __shared__ int shared_replenish_flags[128];
    if (threadIdx.x < 128) {
        shared_replenish_flags[threadIdx.x] = replenish_flags[current_face];
    }

    if (threadIdx.x == 0) {
        int local_min_threshold = min_threshold;
        int local_max_threshold = max_threshold;

        if (shared_replenish_flags[0] < local_min_threshold || shared_replenish_flags[0] > local_max_threshold) {
            replenish_flags[current_face] = local_min_threshold; // Removed __syncthreads()
        }
    }
}
