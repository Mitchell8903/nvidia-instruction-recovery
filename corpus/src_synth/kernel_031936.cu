// task: Calculate the number of lane changes per vehicle (int)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* lane_changes, const int* speeds, long long num_vehicles) {
    if (threadIdx.x >= num_vehicles) return;

    int current_speed = speeds[threadIdx.x + 1]; // Out-of-bounds read
    lane_changes[threadIdx.x] = 0;

    if (current_speed > 60) {
        lane_changes[threadIdx.x] += 1;
    }
}
