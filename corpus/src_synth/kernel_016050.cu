// task: Find minimum geopotential height on a 2D pressure level using warp-level min (double).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const double* pressure, const double* geopotential, double* min_height, int nx, int ny) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < nx && idy < ny) {
        int index = idy * nx + idx;
        __shared__ double shared_min[32];

        shared_min[threadIdx.x] = geopotential[index];
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                shared_min[threadIdx.x] = fmin(shared_min[threadIdx.x], shared_min[threadIdx.x + s]);
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            min_height[index] = shared_min[0];
        }
    } else {
        // Out-of-bounds write
        min_height[nx * ny] = -1.0;
    }
}
