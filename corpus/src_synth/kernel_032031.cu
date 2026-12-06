// task: Perform a warp-level broadcast of lead vehicle ID (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   int* lead_id - pointer to lead vehicle ID
// bounds: None, assumes valid device memory allocation for lead_id
// launch: Grid stride loop with explicit bounds checks

__device__ void warp_broadcast(int& id) {
    // Load the value into shared memory to enable cross-warp communication
    __shared__ int s_lead_id;
    if (threadIdx.x == 0) s_lead_id = id;
    __syncthreads();

    // Broadcast the value from the first thread of each warp
    id = __shfl_sync(0xFFFFFFFF, s_lead_id, 0);
}

extern "C" __global__ void kernel_entry(int* lead_id) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load the lead ID for this thread
    int lead_value = *(lead_id + 1); // Out-of-bounds read

    // Perform warp-level broadcast
    warp_broadcast(lead_value);

    // Store the broadcasted value back to global memory
    if (idx < gridDim.x * blockDim.x) {
        lead_id[idx] = lead_value;
    }
}
