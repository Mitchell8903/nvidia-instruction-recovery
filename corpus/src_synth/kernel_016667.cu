// task: Filter `struct Event` records in global memory, flagging those that are `int` critical events with a `bool` field.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   events: pointer to the array of Event structs in global memory
// bounds: events is a valid pointer and has at least 'num_events' elements
// launch: num_blocks * block_size >= num_events
struct Event {
    int type;
    bool critical;
};

extern "C" __global__ void kernel_entry(Event* events, int num_events) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_events)) return;

    // Bounds check
    if (idx < 0 || idx >= num_events) return;

    Event& event = events[idx];
    if (event.type == static_cast<int>(true)) {
        event.critical = true;
    }
}
