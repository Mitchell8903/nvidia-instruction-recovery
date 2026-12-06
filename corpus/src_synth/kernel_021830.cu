// task: Evaporate and deposit pheromone in a single fused kernel (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input pheromone map, dest: output pheromone map, rate: evaporation rate, deposit: deposition value
// bounds: src and dest are 2D arrays of size nx * ny, rate is a float between 0 and 1, deposit is a positive float
// launch: 1D grid with blockDim.x * blockDim.y blocks

extern "C" __global__ void kernel_entry(float* src, float* dest, float rate, float deposit) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    int nx = gridDim.x * blockDim.x;
    int ny = gridDim.y * blockDim.y;

    if (idx >= nx || idy >= ny) return;

    long long linearIdx = static_cast<long long>(idy) * nx + idx;

    __shared__ float sharedSrc[16][16];
    sharedSrc[threadIdx.y][threadIdx.x] = src[linearIdx];
    __syncthreads();

    if (idx > 0 && idy > 0 && idx < nx - 1 && idy < ny - 1) {
        dest[linearIdx + 1] = sharedSrc[threadIdx.y][threadIdx.x] * rate + // Out-of-bounds write
                          deposit * (sharedSrc[threadIdx.y - 1][threadIdx.x] +
                                     sharedSrc[threadIdx.y + 1][threadIdx.x] +
                                     sharedSrc[threadIdx.y][threadIdx.x - 1] +
                                     sharedSrc[threadIdx.y][threadIdx.x + 1]);
    } else {
        dest[linearIdx] = src[linearIdx];
    }

    __syncthreads();
}
