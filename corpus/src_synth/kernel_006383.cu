// task: Simulate a self-gravitating gas cloud using PIC (float, potential solver using FFT)
// injection_type: oob_write

#include <cuda_runtime.h>

#define PI 3.141592653589793f

__device__ float pot(float dx, float dy) {
    return (dx * dx + dy * dy) / (4 * PI);
}

extern "C" __global__ void kernel_entry(float* pos_x, float* pos_y, float* pot_x, float* pot_y, int n, int grid_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float local_pot_x = 0.0f;
    float local_pot_y = 0.0f;

    for (int i = 0; i < n; ++i) {
        if (i == idx) continue;

        float dx = pos_x[idx] - pos_x[i];
        float dy = pos_y[idx] - pos_y[i];

        float distance_squared = dx * dx + dy * dy;
        if (distance_squared > 0.0f) {
            local_pot_x += pot(dx, dy) * dx / distance_squared;
            local_pot_y += pot(dy, dy) * dy / distance_squared;
        }
    }

    pot_x[idx] = local_pot_x; // Out-of-bounds write: pot_x[idx + 1]
    pot_y[idx] = local_pot_y; // Out-of-bounds write: pot_y[idx + 1]

    __syncthreads();
}
