// task: Schedule new `struct CustomEvent {long time; int type; int agent_idx;}` into a global sorted array, employing binary search for insertion.
// injection_type: waw_data_race

#include <cuda_runtime.h>

struct CustomEvent {
    long time;
    int type;
    int agent_idx;
};

extern "C" __global__ void kernel_entry(CustomEvent *events, int new_event_index) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= events->time) return; // Bounds check

    CustomEvent new_event = events[new_event_index];
    CustomEvent mid_event;
    long start_idx = 0;
    long end_idx = events->time - 1;

    while (start_idx < end_idx) {
        long mid_idx = (start_idx + end_idx) / 2;
        __syncthreads();

        mid_event = events[mid_idx];
        if (mid_event.time < new_event.time) {
            start_idx = mid_idx + 1;
        } else if (mid_event.time > new_event.time) {
            end_idx = mid_idx - 1;
        } else {
            break;
        }
    }

    __syncthreads();
    for (long i = events->time - 1; i >= start_idx; --i) {
        events[i + 1] = events[i];
    }
    // WAW data race vulnerability introduced
    events[start_idx].time = new_event.time;
    events[start_idx].type = new_event.type;
    events[start_idx].agent_idx = new_event.agent_idx;

    events->time++;
}
