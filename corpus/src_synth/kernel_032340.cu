// task: Simulate machine breakdown impact (float, adjust schedule, re-calculate lead times).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x[0] - input data array (float)
// bounds: N > 0
// launch: Grid-stride loop with 1 block and N threads
extern "C" __global__ void kernel_entry(float* x, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Simulate machine breakdown impact
    float breakdown_factor = 0.5f; // Example breakdown factor
    atomicExch(x + idx, x[idx] * breakdown_factor); // Removed atomicity
}
