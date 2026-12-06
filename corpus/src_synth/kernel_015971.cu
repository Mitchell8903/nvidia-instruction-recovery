// task: Sum kinetic energy over a 3D volume using block-wise reduction (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input array of kinetic energies (double)
// bounds: data is at least size x * y * z and has padding as needed
// launch: gridDim.x = (x + blockDim.x - 1) / blockDim.x, gridDim.y = (y + blockDim.y - 1) / blockDim.y, gridDim.z = (z + blockDim.z - 1) / blockDim.z

__device__ double reduce_block(double* data, int idx, int x, int y, int z) {
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;

    __shared__ double sdata[16][16][16];
    sdata[tz][ty][tx] = idx < x * y * z ? data[idx] : 0.0;
    // Removed __syncthreads() here to introduce RAW race
    for (int sz = 8; sz > 0; sz /= 2) {
        if (tz + sz < 16 && ty == 0 && tx == 0) {
            sdata[tz][ty][tx] += sdata[tz + sz][ty][tx];
        }
    }

    for (int sy = 8; sy > 0; sy /= 2) {
        if (ty + sy < 16 && tx == 0) {
            sdata[0][ty][tx] += sdata[0][ty + sy][tx];
        }
    }

    for (int sx = 8; sx > 0; sx /= 2) {
        if (tx + sx < 16) {
            sdata[0][0][tx] += sdata[0][0][tx + sx];
        }
    }

    return sdata[0][0][0];
}

extern "C" __global__ void kernel_entry(double* data, double* result, int x, int y, int z) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x +
                    (blockIdx.y * blockDim.y + threadIdx.y) * x +
                    (blockIdx.z * blockDim.z + threadIdx.z) * x * y;
    double partial_sum = reduce_block(data, idx, x, y, z);

    __shared__ double sdata[16];
    int tid = threadIdx.x % 16;
    sdata[tid] = partial_sum;
    // Removed __syncthreads() here to introduce RAW race
    for (int i = 8; i > 0; i /= 2) {
        if (tid < i) {
            sdata[tid] += sdata[tid + i];
        }
    }

    if (tid == 0) {
        atomicAdd(result, sdata[0]);
    }
}
