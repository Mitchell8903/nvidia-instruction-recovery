// task: Determine reservoir regions with high pressure (int8, create a boolean mask)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   press: input pressure data (int8), mask: output boolean mask (char)
// bounds: gridDim.x * blockDim.x = number of cells in x-direction; 
//         gridDim.y * blockDim.y = number of cells in y-direction;
// launch: 1D grid with block size [blockSizeX, blockSizeY]
extern "C" __global__ void kernel_entry(const int8_t* press, char* mask) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idy >= gridDim.y || idx >= gridDim.x) return;

    const int cellIdx = idy * blockDim.y + idx;
    const int8_t pressure = press[cellIdx];

    // Assuming high pressure is defined as pressure > 100
    mask[cellIdx] = pressure > 100 ? 1 : 0; // Removed atomic guard and replaced with non-atomic write
}
