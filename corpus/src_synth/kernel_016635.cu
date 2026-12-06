// task: Filter `int` events based on a `float` threshold stored in `shared memory` (warp-level comparison).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* events, float threshold) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    extern __shared__ float shared_threshold[];
    shared_threshold[threadIdx.x] = threshold;
    // Removed the syncthreads() here to create a WAR race
    if (events[idx] > static_cast<int>(shared_threshold[0])) {
        events[idx] = 1;
    } else {
        events[idx] = 0;
    }
}
