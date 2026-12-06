// task: Filter `long` time-stamped events using a `warp-level ` __ballot_sync` to identify events within a window.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   events (char*), timestamps (long*), window_size (int)
// bounds: events and timestamps are valid pointers; window_size > 0
// launch: each thread processes one event

__device__ bool within_window(long current_timestamp, long previous_timestamp, int window_size) {
    return abs(current_timestamp - previous_timestamp) <= static_cast<long>(window_size);
}

extern "C" __global__ void kernel_entry(char* events, long* timestamps, int window_size) {
    long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= gridDim.x * blockDim.x - 1) return;

    char current_event = events[tid];
    long current_timestamp = timestamps[tid];
    long previous_timestamp = timestamps[tid + 1];

    bool in_window = within_window(current_timestamp, previous_timestamp, window_size);
    __shared__ bool shared_in_window[32];
    shared_in_window[threadIdx.x] = in_window;
    __syncthreads();

    if (tid % 2 == 0) {
        char result = in_window ? '1' : '0';
        events[tid] = result;
    }
}
