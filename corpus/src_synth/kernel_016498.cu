// task: Filter expired events from a global `struct Event` array (double current_time)
// injection_type: war_data_race

#include <cuda_runtime.h>

struct Event {
    double time;
};

extern "C" __global__ void kernel_entry(Event* events, int num_events, double current_time) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= static_cast<long long>(num_events)) {
        return;
    }

    __shared__ Event shared_event[32];
    shared_event[threadIdx.x] = events[idx];

    if (shared_event[threadIdx.x].time <= current_time) {
        // Expired event, do something here
    }
}
