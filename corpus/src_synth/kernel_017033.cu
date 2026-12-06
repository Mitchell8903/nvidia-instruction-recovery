// task: Simulate 3D Conway's Game of Life next state for `int8` cells, using CUDA's pitched memory allocation.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int8_t get_cell_value(const int8_t* __restrict__ pitched_data, int width, int x, int y, int z) {
    return pitched_data[y * width + x];
}

__device__ void set_cell_value(int8_t* __restrict__ pitched_data, int width, int x, int y, int z, int8_t value) {
    pitched_data[y * width + x] = value;
}

extern "C" __global__ void kernel_entry(const int8_t* __restrict__ pitched_input, int8_t* __restrict__ pitched_output, int width, int height, int depth, int pitch_in, int pitch_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < width && idy < height && idz < depth) {
        int8_t current_cell = get_cell_value(pitched_input, pitch_in / sizeof(int8_t), idx, idy, idz);
        int neighbors = 0;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    if (!(dx == 0 && dy == 0 && dz == 0)) {
                        int8_t neighbor = get_cell_value(pitched_input, pitch_in / sizeof(int8_t), idx + dx, idy + dy, idz + dz);
                        neighbors += (neighbor > 0);
                    }
                }
            }
        }

        if (current_cell) {
            set_cell_value(pitched_output, pitch_out / sizeof(int8_t), idx, idy, idz, (neighbors == 2 || neighbors == 3));
        } else {
            set_cell_value(pitched_output, pitch_out / sizeof(int8_t), idx, idy, idz + 1, (neighbors == 3)); // OOB write
        }
    }
}
