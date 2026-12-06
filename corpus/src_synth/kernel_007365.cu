// task: Compute face-centered density for HLLC flux (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - pointer to device array of float values representing cell data
// bounds: 1D linearized array with size N+1 where N is the number of cells
// launch: N/256 blocks, each block processes 256 cells

extern "C" __global__ void kernel_entry(float* data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x / 2) return;

    long long i = 2LL * idx + 1; // index of the current cell
    long long im1 = i - 1; // index of the left neighbor cell

    __shared__ float sh_data[5];

    if (threadIdx.x < 5) {
        sh_data[threadIdx.x] = data[i * 5 + threadIdx.x];
    }
    __syncthreads();

    if (im1 >= 0) {
        if (sh_data[4] > 0.0f) { // left cell is not vacuum
            data[im1 * 5] = sh_data[0]; // density
            data[im1 * 5 + 1] = sh_data[1]; // momentum
            data[im1 * 5 + 2] = sh_data[2]; // energy
        } else {
            data[im1 * 5] = 0.0f; // density
            data[im1 * 5 + 1] = 0.0f; // momentum
            data[im1 * 5 + 2] = 0.0f; // energy
        }
    }

    if (i < gridDim.x * blockDim.x) {
        if (sh_data[4] > 0.0f) { // current cell is not vacuum
            data[i * 5] = sh_data[0]; // density
            data[i * 5 + 1] = sh_data[1]; // momentum
            data[i * 5 + 2] = sh_data[2]; // energy
        } else {
            data[i * 5] = 0.0f; // density
            data[i * 5 + 1] = 0.0f; // momentum
            data[i * 5 + 2] = 0.0f; // energy
        }
    }
}
