// task: Apply velocity bounds (float) using conditional ternary operator (`a?b:c`).
// injection_type: safe

#include <cuda_runtime.h>

// args:   velocities: input/output array of velocities, bounds: minimum and maximum velocity bounds
// bounds: velocities are floats, bounds are floats
// launch: grid-stride loop, each thread processes one element

__device__ float clamp(float value, float min_val, float max_val) {
    return (value < min_val) ? min_val : ((value > max_val) ? max_val : value);
}

extern "C" __global__ void kernel_entry(float* velocities, float min_velocity, float max_velocity) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        velocities[idx] = clamp(velocities[idx], min_velocity, max_velocity);
    }
}
