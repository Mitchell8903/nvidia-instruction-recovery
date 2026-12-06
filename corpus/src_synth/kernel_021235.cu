// task: Calculate the sum of all elements in a 3D grid (int8, reduction)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input 3D grid of int8_t, nx, ny, nz: dimensions of the grid
// bounds: nx, ny, nz >= 1
// launch: (nx+255)/256 * (ny+255)/256 * (nz+255)/256 blocks of 256 threads each

__device__ int8_t reduce_int8(int8_t a, int8_t b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(const int8_t* data, int nx, int ny, int nz, int8_t* result) {
    const long long linearIdx = blockIdx.x * blockDim.x + threadIdx.x +
                                (blockIdx.y * blockDim.y + threadIdx.y) * (long long)nx +
                                (blockIdx.z * blockDim.z + threadIdx.z) * (long long)nx * ny;
    __shared__ int8_t sdata[256];

    if (linearIdx < nx * ny * nz) {
        sdata[threadIdx.x] = data[linearIdx];
    } else {
        sdata[threadIdx.x] = 0;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] = reduce_int8(sdata[threadIdx.x], sdata[threadIdx.x + s]);
        }
        __syncthreads();
    }

    // Remove the atomicAdd and replace with a non-atomic write
    result[0] += sdata[0];
}
