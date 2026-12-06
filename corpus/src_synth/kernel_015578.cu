// task: Simulate `float` permafrost active layer thickness change.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input float array representing temperature data
// bounds: each element is a temperature value, grid size must be 1D
// launch: one block per thread, linearly indexed

extern "C" __global__ void kernel_entry(float* in) {
    int idx = threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        // WAR data race vulnerability introduced by removing the syncthreads barrier
        // Each element is incremented by 0.1 without synchronization
        in[idx] += 0.1f;
    }
}
