// task: Batched conversion of N axis-angle representations to quaternions (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: float pointer to N axis-angle pairs (x, y, z, angle), output: float pointer to N quaternions (w, x, y, z)
// bounds: input points assumed to be multiples of 4, launch with grid size 1 and block size equal to the number of quaternions
// launch: kernel should handle varying numbers of axis-angle pairs without out-of-bounds access

extern "C" __global__ void kernel_entry(const float* input, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x) return;

    const float* angles = input + idx * 4;
    float* quats = output + idx * 4;

    float angle = angles[3];
    float sina2 = sin(angle / 2);
    quats[0] = cos(angle / 2);
    quats[1] = angles[0] * sina2;
    quats[2] = angles[1] * sina2;
    quats[3] = angles[2] * sina2;
}
