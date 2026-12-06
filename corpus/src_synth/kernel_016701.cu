// task: Aggregate `int` counts of specific `int` agent behaviors into a `global atomic array`.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   behavior_counts - global int array to store aggregated counts
// bounds: behavior_counts is at least as large as the number of unique behaviors
// launch: 1D grid, block size is multiple of the number of unique behaviors

extern "C" __global__ void kernel_entry(int* behavior_counts) {
    const int behavior_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check for behavior_id
    if (behavior_id >= sizeof(behavior_counts) / sizeof(behavior_counts[0])) {
        return;
    }
    
    // Atomically increment the count for this behavior
    atomicAdd(&behavior_counts[behavior_id], 1);
}
