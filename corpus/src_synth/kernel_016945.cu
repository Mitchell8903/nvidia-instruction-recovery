// task: Propagate 2D BML Traffic Model next state, simulating lane changes for congestion avoidance.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* bml_data, int num_lanes, float congestion_threshold) {
    const int lane_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane_id >= num_lanes) return;

    char* lane_data = &bml_data[lane_id];
    char left_neighbor = (lane_id > 0) ? bml_data[lane_id - 1] : '\0';
    char right_neighbor = (lane_id < num_lanes - 1) ? bml_data[lane_id + 1] : '\0';

    if ((left_neighbor == 'V' && congestion_threshold < 0.5f) || (right_neighbor == 'V' && congestion_threshold > 0.5f)) {
        lane_data[1] = 'L';
    } else {
        lane_data[1] = lane_data[0];
    }

    __syncthreads(); // Injected barrier divergence
}
