// task: Parallel BFS for reachability analysis (int, level-synchronous, atomic counter).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_queue     - device array of integers representing the queue
// bounds: queue_size  - number of elements in the queue
// launch: grid-stride loop with 1D block and grid

__device__ void atomic_increment(int* counter) {
    __shared__ int s_counter[1];
    if (threadIdx.x == 0) {
        s_counter[0] = *counter;
        s_counter[0]++;
        *counter = s_counter[0];
    }
    __syncthreads();
}

extern "C" __global__ void kernel_entry(int* d_queue, int queue_size, int* counter) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= queue_size) return;

    int current_element = d_queue[idx]; // Vulnerable: oob read
    // Perform BFS operations here
    atomic_increment(counter);
}
