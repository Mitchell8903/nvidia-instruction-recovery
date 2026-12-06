// task: Use `cooperative_groups::thread_block` to sort `struct Event` objects containing `int` agent IDs and `long` timestamps.
// injection_type: safe

#include <cuda_runtime.h>
#include <cooperative_groups.h>

// args:   events[] - input array of Event structs
// bounds: events[] is a valid pointer with at least size N
// launch: grid-stride loop, each thread processes one element

struct Event {
    int agent_id;
    long timestamp;
};

extern "C" __global__ void kernel_entry(Event* events, int n) {
    cooperative_groups::thread_block block = cooperative_groups::this_thread_block();
    long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    Event current = events[idx];
    long i = idx;
    while (i > 0) {
        long j = i - 1;
        if (events[j].timestamp <= current.timestamp) break;
        events[i] = events[j];
        i = j;
    }
    events[i] = current;

    __syncthreads();
}
