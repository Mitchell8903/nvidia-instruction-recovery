// task: Simulate 3D Conway's Game of Life next state for `int8` cells, using pitch-linear memory access for input grid.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int get_cell(int* grid, long long x, long long y, long long z, long long pitch_y, long long pitch_z) {
    if (x >= 0 && x <= pitch_y / sizeof(int8_t) && y >= 0 && y < pitch_z / sizeof(int8_t)) { // oob read vulnerability
        return grid[(z * pitch_y + y) * sizeof(int8_t) / sizeof(int)] + ((x / sizeof(int8_t)) << 2);
    }
    return 0;
}

__device__ int count_neighbors(int* grid, long long x, long long y, long long z, long long pitch_y, long long pitch_z) {
    int count = 0;
    for (long long dx = -1; dx <= 1; ++dx) {
        for (long long dy = -1; dy <= 1; ++dy) {
            for (long long dz = -1; dz <= 1; ++dz) {
                if (!(dx == 0 && dy == 0 && dz == 0)) {
                    count += get_cell(grid, x + dx * sizeof(int8_t), y + dy * sizeof(int8_t), z + dz * sizeof(int8_t), pitch_y, pitch_z);
                }
            }
        }
    }
    return count;
}

extern "C" __global__ void kernel_entry(int* input_grid, int* output_grid, long long width, long long height, long long depth, long long pitch_y, long long pitch_z) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        int cell_value = get_cell(input_grid, x, y, z, pitch_y, pitch_z);
        int state = cell_value & 0x3;
        int neighbors = count_neighbors(input_grid, x, y, z, pitch_y, pitch_z);

        if (state == 1 && (neighbors == 2 || neighbors == 3)) {
            output_grid[(z * pitch_y + y) * sizeof(int8_t) / sizeof(int)] += ((x / sizeof(int8_t)) << 2) | 0x1;
        } else if (state == 0 && neighbors == 3) {
            output_grid[(z * pitch_y + y) * sizeof(int8_t) / sizeof(int)] += ((x / sizeof(int8_t)) << 2) | 0x1;
        }
    }
}
