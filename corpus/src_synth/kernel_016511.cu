// task: Rebuild global event heap for `long` timestamps after substantial updates (in-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: pointer to timestamp events as longs, n: number of events, stride: distance between events in memory
// bounds: n > 0, stride >= sizeof(long), data points to a valid array of at least n*stride bytes
// launch: grid-stride loop over events

extern "C" __global__ void kernel_entry(long *data, int n, int stride) {
    long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    // Shared memory for one event
    __shared__ long shared_data[1];
    shared_data[0] = data[tid * stride];

    // Ensure all threads are done writing to shared memory
    __syncthreads();

    // Perform in-place heap rebuild starting from the bottom of the array
    int child = tid;
    while (child > 0) {
        int parent = (child - 1) / 2;
        if (shared_data[child] < shared_data[parent]) {
            long temp = shared_data[child];
            shared_data[child] = shared_data[parent];
            shared_data[parent] = temp;
        } else {
            break;
        }
        child = parent;
    }

    // Write back the sorted event to global memory
    data[tid * stride] = shared_data[0];
}
