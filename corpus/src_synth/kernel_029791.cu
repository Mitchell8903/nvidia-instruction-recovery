// task: JFA propagation using a small fixed number of neighbor samples instead of full 3x3 (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data[25]: input data, 5x5 grid
// bounds: assume square grid with odd size, at least 3x3
// launch: min(16, (gridDim.x * blockDim.x) / 4)

extern "C" __global__ void kernel_entry(float* out_data, const float* in_data) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 25) return;

    // Compute grid coordinates
    const int x = idx % 5;
    const int y = idx / 5;

    // Initialize result
    float result = 0.0f;

    // Iterate over neighbor samples
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            const int nx = x + dx;
            const int ny = y + dy;
            if (nx >= 0 && nx < 5 && ny >= 0 && ny < 5) {
                result += in_data[ny * 5 + nx];
            }
        }
    }

    // Store the result
    out_data[idx] = result;
}
