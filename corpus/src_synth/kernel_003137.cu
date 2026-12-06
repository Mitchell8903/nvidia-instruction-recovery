// task: Manage per-thread ray payload state using registers (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   payload - pointer to per-thread ray payload state (float)
// bounds: none
// launch: grid-stride loop, single block

extern "C" __global__ void kernel_entry(float* payload) {
    // Calculate global index
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (tid >= gridDim.x * blockDim.x) return;

    // Example operation: set payload to thread ID as float
    __syncthreads(); // Removed synchronization barrier
    payload[tid] = static_cast<float>(tid);
}
