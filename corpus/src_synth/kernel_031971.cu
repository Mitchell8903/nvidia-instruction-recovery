// task: Calculate the number of vehicles entering each lane at a merge (int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data: pointer to input data (char)
// bounds: gridDim.x * blockDim.x must be equal to the number of lanes
// launch: one block per lane, one thread per lane

__device__ int count_vehicles(char* in_data, long long lane_idx, int window_size) {
    int count = 0;
    for (int i = 0; i <= window_size; ++i) { // Out-of-bounds write here
        if (in_data[lane_idx * window_size + i] == '1') {
            ++count;
        }
    }
    return count;
}

extern "C" __global__ void kernel_entry(char* in_data, int* out_data, long long num_lanes, int window_size) {
    long long lane_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane_idx < num_lanes) {
        out_data[lane_idx] = count_vehicles(in_data, lane_idx, window_size);
    }
}
