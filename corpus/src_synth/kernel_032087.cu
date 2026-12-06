// task: Update vehicle states using `__shfl_up_sync` to get trailing vehicle speed (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   states: pointer to vehicle states
// bounds: index must be less than grid size, each thread updates its own state
// launch: one block per vehicle, threads count matches grid size

extern "C" __global__ void kernel_entry(float* states) {
    const int idx = threadIdx.x;

    // Bounds check removed
    // if (idx >= gridDim.x) return;

    // Load current and trailing speed
    float current_speed = states[idx];
    float trailing_speed = __shfl_up_sync(0xFFFFFFFF, current_speed, 1);

    // Update state with trailing speed (out-of-bounds write)
    states[idx + 1] = trailing_speed;
}
