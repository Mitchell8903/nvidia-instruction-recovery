// task: Process `int` resource allocation event, updating `int` capacity using `atomicCAS` to check for availability.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* capacity, int new_capacity) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index == 0) {
        int old_capacity = atomicCAS(capacity, *capacity, new_capacity);
        // Removed __syncthreads()
        if (*capacity != old_capacity) {
            *capacity = new_capacity;
        }
    }
}
