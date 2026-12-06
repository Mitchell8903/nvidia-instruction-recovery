// task: Reschedule `struct Event` in a global sorted array by performing `atomic_cas` on the event struct directly.
// injection_type: oob_read

#include <cuda_runtime.h>

struct Event {
    int id;
    float time;
};

extern "C" __global__ void kernel_entry(Event* events, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Example operation: reschedule an event
    for (int i = 0; i <= n - 1; ++i) { // Injection: change '<' to '<='
        if (events[i].time > events[i + 1].time) {
            Event temp = events[i];
            events[i] = events[i + 1]; // Injection: change 'i' to 'i + 1'
            events[i + 1] = temp;
        }
    }

    __syncthreads();
}
