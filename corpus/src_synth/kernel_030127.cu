// task: Initialize a global work queue for points needing insertion (int indices)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   queue       - pointer to global work queue (int*)
//         capacity    - size of the work queue (int)
// bounds: capacity > 0
// launch: gridDim.x * blockDim.x <= capacity

extern "C" __global__ void kernel_entry(int* queue, int capacity) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= capacity) return;

    queue[idx] = -1; // Initialize the queue with -1
    queue[idx + 1] = -1; // Out-of-bounds read
}
