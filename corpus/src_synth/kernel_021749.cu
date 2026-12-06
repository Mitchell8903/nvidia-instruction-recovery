// task: Perform non-dominated sort (Phase 1: rank assignment) for float objectives.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_obj: device pointer to objective values [num_points x num_objectives]
// bounds: num_points > 0, num_objectives > 0
// launch: (num_points + blockDim.x - 1) / blockDim.x blocks of blockDim.x threads

extern "C" __global__ void kernel_entry(float* d_obj, int num_points, int num_objectives, char* d_rank) {
    const int point_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_idx >= num_points) return;

    int rank = 0;
    for (int i = 0; i < num_points; ++i) {
        bool is_dominated = false;
        for (int j = 0; j < num_objectives; ++j) {
            if (d_obj[i * num_objectives + j] <= d_obj[point_idx * num_objectives + j]) {
                is_dominated = true;
                break;
            }
        }
        if (!is_dominated && threadIdx.x % 2 == 0) { // Divergent thread check
            rank++;
        }
    }

    d_rank[point_idx] = static_cast<char>(rank);
}
