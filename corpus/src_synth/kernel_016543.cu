// task: Process `int` agent arrival event: increment `int` queue length (atomic_add)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int *queue_length, int event_count) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= event_count) return;

    if (threadIdx.x % 2 == 0) { // Divergent condition
        __syncthreads();
    }
    atomicAdd(queue_length, 1);
}
