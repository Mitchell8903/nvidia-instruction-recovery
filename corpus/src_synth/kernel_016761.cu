// task: Perform `warp-level reduction` to find `int` earliest `int` event ID within a `thread block tile`.
// injection_type: oob_write

// args:   events: pointer to int array of events, count: number of events per thread block
// bounds: count is positive
// launch: 1D grid with blockDim.x threads, no shared memory

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* events, int count) {
    const int tid = threadIdx.x;
    const int lane = tid & 0x1f;

    // Load event IDs into registers
    unsigned int myEvent = (tid < count) ? events[tid] : INT_MAX;  // Initialize with maximum value if out of bounds

    // Warp-level reduction to find the earliest event ID
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        __syncthreads();  // Ensure all reads are visible
        if (lane < offset && tid + offset < count) {
            myEvent = min(myEvent, events[tid + offset]);
        }
    }

    // Write the result to global memory
    if (lane == 0) {
        events[blockIdx.x] = myEvent;
    }
}
