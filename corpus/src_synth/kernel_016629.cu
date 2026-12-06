// task: Update `int8_t` occupancy status for grid cells adjacent to an agent based on its `float3` position event.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos - float3 agent position, occ - int8_t* occupancy status array, width - int width of grid, height - int height of grid
// bounds: pos.x and pos.y are within [0, 1), pos.z is within [0, 256), occ is at least (width * height) elements
// launch: gridDim.x * blockDim.x should be >= width and gridDim.y * blockDim.y should be >= height

extern "C" __global__ void kernel_entry(float3* pos, int8_t* occ, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float3 p = pos[y * width + x];
        float dx = fminf(fmaxf(p.x - 0.5f, 0.0f), 1.0f);
        float dy = fminf(fmaxf(p.y - 0.5f, 0.0f), 1.0f);

        int x_off[4] = { -1, 0, 1, 0 };
        int y_off[4] = { 0, -1, 0, 1 };

        for (int i = 0; i < 4; ++i) {
            long long nx = x + x_off[i];
            long long ny = y + y_off[i];

            // Out-of-bounds read vulnerability: change <= to <
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                occ[ny * width + nx] = 1;
            }
        }
    }
}
