// task: Perform bulk removal of completed events from global `long` timestamp array (prefix sum for compaction)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   event_count - number of events, timestamps - global array of long timestamps, valid_flags - global array of bools indicating if an event is valid
// bounds: 0 <= event_count <= gridDim.x * blockDim.x
// launch: Launch with at least ceil(event_count / (blockDim.x * gridDim.x)) blocks

extern "C" __global__ void kernel_entry(int* event_count, long* timestamps, bool* valid_flags) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < *event_count) {
        if (!valid_flags[idx]) {
            for (int i = idx; i < *event_count - 1; ++i) {
                timestamps[i] = timestamps[i + 1];
                valid_flags[i] = valid_flags[i + 1];
            }
            *event_count -= 1;
            --idx; // Removed __syncthreads()
        }
    }
}
