// task: Sort `struct Event` objects in shared memory by `int` event type, then by `long` timestamp.
// injection_type: safe

// args:   events - pointer to array of Event structs; numEvents - number of Events to sort
// bounds: events is valid for 0 <= i < numEvents, where each Event struct has members int type and long timestamp
// launch: grid-stride loop; may assume 1D block size; shared memory limit depends on max event count

#include <cuda_runtime.h>

struct Event {
    int type;
    long timestamp;
};

__device__ bool lessThan(Event a, Event b) {
    if (a.type == b.type) return a.timestamp < b.timestamp;
    return a.type < b.type;
}

extern "C" __global__ void kernel_entry(Event* events, int numEvents) {
    __shared__ Event sharedMem[256];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < numEvents) {
        sharedMem[tid] = events[gid];
    } else {
        sharedMem[tid].type = INT_MAX; // Use a sentinel value to avoid reading out of bounds
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x) {
            if (!lessThan(sharedMem[tid], sharedMem[tid + s])) {
                Event temp = sharedMem[tid];
                sharedMem[tid] = sharedMem[tid + s];
                sharedMem[tid + s] = temp;
            }
        }
        __syncthreads();
    }

    if (gid < numEvents) {
        events[gid] = sharedMem[tid];
    }
}
