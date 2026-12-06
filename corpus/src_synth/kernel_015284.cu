// task: Identify `int` collapsed dark matter structures using density threshold.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_density: input density field (float)
//         d_structure: output structure mask (int)
//         w, h, d: dimensions of the grid (int)
// bounds: all indices are within [0, dim-1]
// launch: 2D grid with block size (16, 16)

extern "C" __global__ void kernel_entry(float* d_density, int* d_structure, int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    __shared__ float s_density[16][16];
    s_density[threadIdx.y][threadIdx.x] = d_density[y * w + x];
    __syncthreads();

    const int px = min(x + 2, w - 1); // Shift write index by +1
    const int py = min(y + 2, h - 1);

    float sum = s_density[threadIdx.y][threadIdx.x] +
                s_density[0][threadIdx.x] + s_density[15][threadIdx.x] +
                s_density[threadIdx.y][0] + s_density[threadIdx.y][15];
    if (s_density[threadIdx.y][threadIdx.x] > sum * 0.8f) {
        d_structure[y * w + x] = 1;
    } else {
        d_structure[y * w + x] = 0;
    }
}
