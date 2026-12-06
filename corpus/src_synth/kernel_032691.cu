// task: Spatial population dynamics (int, cellular automaton, shared memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int* grid_in,
    int* grid_out,
    const int width,
    const int height
) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const long long idx = y * width + x;

    // Example rule: Cell lives if it has exactly 2 or 3 live neighbors
    int count = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            long long nx = x + j;
            long long ny = y + i;
            if (nx == x && ny == y) continue;
            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
            count += grid_in[ny * width + nx];
        }
    }

    if (grid_in[idx] == 1 && (count == 2 || count == 3)) {
        grid_out[idx] = 1; // WAW race introduced here
    } else if (grid_in[idx] == 0 && count == 3) {
        grid_out[idx] = 1;
    } else {
        grid_out[idx] = 0;
    }
}
