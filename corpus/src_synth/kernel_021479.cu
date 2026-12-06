// task: Batched update of float moth and flame positions
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   moths_and_flames: pointer to array of [moth_x, moth_y, flame_x, flame_y] floats
// bounds: moths_and_flames points to a contiguous array of size 4*batch_size
// launch: gridDim.x * blockDim.x should be at least batch_size

extern "C" __global__ void kernel_entry(float* moths_and_flames) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    // Bounds check
    const long long i = static_cast<long long>(idx) * 4;
    if (i < 0 || i >= 4 * blockDim.x * gridDim.x) return;

    // Update moth position
    float dx_moth = moths_and_flames[i + 2] - moths_and_flames[i];
    float dy_moth = moths_and_flames[i + 3] - moths_and_flames[i + 1];
    moths_and_flames[i] += dx_moth * 0.1f;
    moths_and_flames[i + 1] += dy_moth * 0.1f;

    // Update flame position
    float dx_flame = moths_and_flames[i - 2] - moths_and_flames[i - 4];
    float dy_flame = moths_and_flames[i - 1] - moths_and_flames[i - 3];
    moths_and_flames[i + 2] += dx_flame * 0.1f;
    moths_and_flames[i + 3] += dy_flame * 0.1f;
}
