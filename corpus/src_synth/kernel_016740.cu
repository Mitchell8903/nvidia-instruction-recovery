// task: Implement a `global array of linked lists` for `int` events, using `atomic_cas` for list manipulation.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   events (input array of int events), numEvents (int), listHead (output pointer to head of linked list)
// bounds: events is not null, numEvents > 0
// launch: grid-stride loop, block size must be at least numEvents

__device__ void insertNode(int* listHead, int event) {
    int expected = -1;
    int desired = event;
    while (!atomicCAS(listHead, expected, desired)) {
        expected = *listHead;
    }
}

extern "C" __global__ void kernel_entry(const int* events, int numEvents, int* listHead) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numEvents) {
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        insertNode(listHead, events[idx]);
    }
}
