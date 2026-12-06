// task: Check if any `int` events are scheduled within a `double` lookahead window in global memory
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   events: pointer to array of int events
//         event_count: number of events
//         lookahead: double lookahead window
// bounds: events is a valid pointer, event_count > 0, lookahead >= 0
// launch: gridDim.x * blockDim.x must be greater than or equal to event_count

__device__ bool check_events(const int* events, int event_count, double lookahead) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= event_count) {
        return false;
    }

    int current_event = events[idx];
    for (int i = 1; i <= event_count; ++i) { // Injection: change '<' to '<='
        int next_idx = idx + i;
        if (next_idx >= event_count) {
            break;
        }
        int next_event = events[next_idx];
        double time_diff = static_cast<double>(next_event - current_event);
        if (time_diff <= lookahead) {
            return true;
        }
    }

    return false;
}

extern "C" __global__ void kernel_entry(const int* events, int event_count, double lookahead) {
    bool result = check_events(events, event_count, lookahead);
    // Assume output is handled by external code
}
