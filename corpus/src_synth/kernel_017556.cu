// task: Apply velocity limits to N joint velocity vectors with saturation (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   velocities[N]: input/output array of joint velocities
// bounds: N >= 1
// launch: grid-stride loop, no dependencies between threads

__device__ float clamp(float value, float min_value, float max_value) {
    return fmaxf(fminf(value, max_value), min_value);
}

extern "C" __global__ void kernel_entry(float* velocities, int N, float velocity_limit) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N) return;

    velocities[index] = clamp(velocities[index + 1], -velocity_limit, velocity_limit); // Out-of-bounds read
}
