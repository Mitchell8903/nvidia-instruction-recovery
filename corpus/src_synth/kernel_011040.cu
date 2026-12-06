// task: Filter int32 column by equality (val == K).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   val: The value to filter against.
// bounds: input is a valid pointer; n is positive and within bounds of allocated memory.
// launch: grid stride loop; no special constraints on block size.
extern "C" __global__ void kernel_entry(int* input, int n, int val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Injected WAW data race vulnerability
    atomicExch(&input[idx], 0);  // Change to non-atomic write

    if (input[idx] == val) {
        // Optionally perform some action here
    }
}
