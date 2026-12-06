// task: Update vehicle states using `__shfl_sync` for leader info broadcast (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* states - Array of vehicle states to update
// bounds: states array is valid for 0 <= idx < num_vehicles
// launch: gridDim.x = ceil(num_vehicles / blockDim.x)

__device__ float getLeaderInfo(float* states, int idx, int num_vehicles) {
    int leaderIdx = min(idx + 1, num_vehicles); // Vulnerable line: out-of-bounds read
    return __shfl_sync(0xFFFFFFFF, states[leaderIdx], leaderIdx % blockDim.x, blockDim.x);
}

extern "C" __global__ void kernel_entry(float* states, int num_vehicles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vehicles) return;

    float leaderInfo = getLeaderInfo(states, idx, num_vehicles);
    states[idx] += leaderInfo; // Update vehicle state using leader info
}
