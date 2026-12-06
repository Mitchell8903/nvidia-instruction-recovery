// task: Apply NS model with distinct maximum speeds for different vehicle types (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   max_speeds: array of maximum speeds per vehicle type [in]
// bounds: each thread processes one vehicle type
// launch: grid size = number of vehicle types, block size = 1

__device__ int clamp(int value, int min_val, int max_val) {
    return (value < min_val) ? min_val : ((value > max_val) ? max_val : value);
}

extern "C" __global__ void kernel_entry(const int* max_speeds, int* speeds) {
    const int tid = blockIdx.x;
    if (tid >= gridDim.x) return;

    const int max_speed = max_speeds[tid];
    int speed = speeds[tid];

    // Inject out-of-bounds read by shifting the index by +1
    speed = clamp(speed, 0, max_speed); // Original line
    speed = clamp(speeds[tid + 1], 0, max_speed); // Injected oob-read

    speeds[tid] = speed;
}
