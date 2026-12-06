// task: Atomic minimum of IK error for multiple solutions (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   ik_errors[output]: array to store minimum IK errors
// bounds: input size must be at least 1, output size must be at least 1
// launch: grid-stride loop over the input array
extern "C" __global__ void kernel_entry(float* ik_errors) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sizeof(ik_errors) / sizeof(ik_errors[0])) return;

    float min_error = ik_errors[idx];
    for (int i = 1; i < gridDim.x * blockDim.x; ++i) {
        int global_idx = idx + i * blockDim.x * gridDim.x;
        if (global_idx >= sizeof(ik_errors) / sizeof(ik_errors[0])) break;
        min_error = fminf(min_error, ik_errors[global_idx]);
    }
    // Removed the synchronization barrier
    ik_errors[idx] = min_error;  // Race condition here
}
