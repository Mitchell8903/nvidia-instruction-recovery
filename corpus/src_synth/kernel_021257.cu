// task: Perform a batched bitwise AND operation on state flags (int)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* states, int* results, const int* masks, int num_states) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= num_states) return;

    results[gid] = states[gid] & masks[gid];
}
