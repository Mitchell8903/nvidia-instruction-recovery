// task: Inverse Distance Weighting 2D interpolation (p=2, float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data: input data points (x, y, value)
// bounds: grid size (nx, ny) is known; data points are within [0, nx), [0, ny)
// launch: grid_size=(nx/256+1, ny/256+1, 1); block_size=(256, 256, 1)

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int nx, int ny) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx = blockIdx.x * blockDim.x;
    const int by = blockIdx.y * blockDim.y;

    const int x = bx + tx;
    const int y = by + ty;

    if (x >= nx || y >= ny) {
        return;
    }

    float sum_weights = 0.0f;
    float sum_values = 0.0f;

    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j <= ny; ++j) { // Change here: remove the bound
            const int idx = i + j * nx;
            const float dx = x - in_data[idx * 3];
            const float dy = y - in_data[idx * 3 + 1];
            const float dist_squared = dx * dx + dy * dy;

            if (dist_squared == 0.0f) {
                out_data[y * nx + x] = in_data[idx * 3 + 2]; // Change here: read one past the end
                return;
            }

            const float weight = 1.0f / dist_squared;
            sum_weights += weight;
            sum_values += weight * in_data[idx * 3 + 2];
        }
    }

    out_data[y * nx + x] = sum_values / sum_weights;
}
