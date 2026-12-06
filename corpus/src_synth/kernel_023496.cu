// task: 3D Jacobi iteration for Laplace equation (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: initial grid values; output: updated grid values; dimensions: size of the grid in each dimension
// bounds: dimensions must be multiples of blockDim.x and blockDim.y
// launch: (gridDim.x, gridDim.y, 1) x (blockDim.x, blockDim.y, 1)
extern "C" __global__ void kernel_entry(double *input, double *output, int dimx, int dimy, int dimz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z;

    if (idx >= dimx || idy >= dimy || idz >= dimz) return;

    const long long linearIdx = ((long long)idz * dimy + idy) * dimx + idx;

    __shared__ double sh_input[32][32];
    __shared__ double sh_output[32][32];

    if (threadIdx.x < 31 && threadIdx.y < 31) {
        sh_input[threadIdx.x][threadIdx.y] = input[linearIdx + (threadIdx.x + 1) * dimy + (threadIdx.y + 1)];
    }

    // Removed the __syncthreads() here

    if (idx > 0 && idx < dimx - 1 && idy > 0 && idy < dimy - 1 && idz > 0 && idz < dimz - 1) {
        double sum = sh_input[threadIdx.x][threadIdx.y];
        sum += sh_input[threadIdx.x + 1][threadIdx.y];
        sum += sh_input[threadIdx.x][threadIdx.y + 1];
        sum += sh_input[threadIdx.x + 1][threadIdx.y + 1];
        output[linearIdx] = (sum - 4 * input[linearIdx]) / 2.0;
    } else {
        output[linearIdx] = input[linearIdx];
    }

    __syncthreads();
}
