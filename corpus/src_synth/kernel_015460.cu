// task: Calculate shortwave radiation absorption by `float` water vapor in atmospheric column.
// injection_type: safe

#include <cuda_runtime.h>

// args:   density: float* - pointer to water vapor density array, [n_cols * n_rows]
//         altitude: float* - pointer to altitude array, [n_cols * n_rows]
//         radiation: float* - pointer to output radiation absorption array, [n_cols * n_rows]
// bounds: n_cols > 0, n_rows > 0
// launch: (n_cols + 255) / 256, (n_rows + 255) / 256

__device__ float calculate_absorption(float density, float altitude) {
    // Example absorption formula (simplified)
    return density * altitude * 0.1f;
}

extern "C" __global__ void kernel_entry(
    const float* density,
    const float* altitude,
    float* radiation,
    int n_cols,
    int n_rows
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x - 1;
    int row = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (col < 0 || col >= n_cols || row < 0 || row >= n_rows) return;

    long long index = static_cast<long long>(row) * n_cols + col;

    radiation[index] = calculate_absorption(density[index], altitude[index]);
}
