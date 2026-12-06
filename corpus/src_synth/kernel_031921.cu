// task: Store simulation event logs to global memory (int)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* events, int log_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= log_size) return;

    // Simulate event log generation
    events[idx] = idx;  // Store the event ID as a simple simulation

    __syncthreads();
}
