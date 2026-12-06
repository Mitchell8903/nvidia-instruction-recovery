// task: Compute path velocity profile based on acceleration limits (float, trapezoidal).
// injection_type: oob_write

// args:   velocities: output array of path velocities, accelerations: input array of acceleration limits, times: input array of time points
// bounds: velocities is at least as large as times, accelerations is one element larger than times
// launch: grid stride loop, each block processes multiple elements

#include <cuda_runtime.h>

__device__ float clamp(float value, float min, float max) {
    return (value < min) ? min : ((value > max) ? max : value);
}

extern "C" __global__ void kernel_entry(float* velocities, const float* accelerations, const float* times) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = times[0];
    
    if (idx < n - 1) {
        float t_start = times[idx];
        float t_end = times[idx + 1]; // OOB access here
        float a_max = accelerations[idx + 1];
        float v_max = clamp(a_max * (t_end - t_start), 0.0f, 25.0f); // Example velocity limit
        
        velocities[idx] = v_max; // Trapezoidal rule simplification for constant acceleration
    }
}
