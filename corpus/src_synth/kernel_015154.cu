// task: Assign raw detector data to event containers (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* raw_data, int* event_containers, int data_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= data_size) return;

    // Example operation: assign raw data to event containers
    if (threadIdx.x % 2 == 0) {
        event_containers[idx] = raw_data[idx];
        __syncthreads(); // Barrier divergence introduced here
    }
}
