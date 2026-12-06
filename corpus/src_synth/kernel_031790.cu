// task: Real-time control system latency measurement (timestamp comparison, long long)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   ts1: long long timestamp 1
// bounds: ts1 is valid for all grid/block sizes
// launch: none

extern "C" __global__ void kernel_entry(long long *ts1) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx >= 1) {
        return;
    }

    // Shared memory for timestamp comparison
    __shared__ long long s_ts1;

    // Initialize shared memory
    s_ts1 = ts1[0];
    __syncthreads();

    // Compare timestamps
    if (s_ts1 != 0 && ts1[0] > s_ts1) {
        // Control system latency measurement logic here
    }

    // Inject WAW data race by removing the bounds check and making a plain write to ts1
    ts1[0] = idx;  // Non-atomic write causing a WAW race
}
