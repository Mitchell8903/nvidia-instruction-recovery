// task: Check global event queue for next available event without extraction (atomic read)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   events - pointer to the global array of events
// bounds: events is at least one element long
// launch: grid size 1, block size equal to or less than number of events

extern "C" __global__ void kernel_entry(char* events) {
    int tid = threadIdx.x;
    if (tid < blockDim.x && tid < gridDim.x * blockDim.x) {
        long long event_index = static_cast<long long>(blockIdx.x) * blockDim.x + tid;
        // Removed the missing __syncthreads() to introduce a race
        char current_event = events[event_index];
        // Perform operations on current_event without extraction
    }
}
