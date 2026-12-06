// task: Schedule `int8_t` sub-events by splitting a larger `struct Event` and inserting them into a global min-heap.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   events: pointer to array of Event structs, numEvents: number of events, heapSize: size of the min-heap
// bounds: events must be at least numEvents long, heapSize must be at least numEvents + 1
// launch: gridDim.x * blockDim.x >= numEvents

struct Event {
    int8_t subEvent;
};

extern "C" __global__ void kernel_entry(Event* events, const int numEvents, const int heapSize) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < numEvents) {
        // Insertion into min-heap
        Event event = events[idx];
        int8_t subEvent = event.subEvent;
        int pos = heapSize - 1 + idx; // Out-of-bounds write: pos should be at most heapSize - 2

        while (pos > 0) {
            int parent = (pos - 1) / 2;
            if (events[parent].subEvent <= subEvent) break;
            events[pos] = events[parent];
            pos = parent;
        }
        events[pos + 1] = event; // Out-of-bounds write: writing one past the end of the array
    }
}
