// task: Apply boundary clamping to float firefly positions after update
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* positions - pointer to firefly positions
// bounds: positions array is of size N and each position is a 3D vector (x, y, z)
// launch: grid-stride loop with blockDim.x = 128

__device__ void clamp_position(float& x, float& y, float& z) {
    const float bound = 100.0f;
    x = fmaxf(fminf(x, bound), -bound);
    y = fmaxf(fminf(y, bound), -bound);
    z = fmaxf(fminf(z, bound), -bound);
}

extern "C" __global__ void kernel_entry(float* positions) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long N = gridDim.x * blockDim.x;

    if (idx < N) {
        float x = positions[idx];
        float y = positions[N + idx];
        float z = positions[2 * N + idx];

        clamp_position(x, y, z);

        // Injected WAW race
        positions[idx] = 0.0f; // Plain non-atomic write
        positions[N + idx] = 1.0f; // Plain non-atomic write
        positions[2 * N + idx] = 2.0f; // Plain non-atomic write
    }
}
