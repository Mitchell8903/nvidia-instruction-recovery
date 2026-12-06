// task: Compute cell-wise CFL number (float, max reduction using warp intrinsics)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dt (time step size), dx (grid spacing in x), dy (grid spacing in y)
// bounds: grid size is at least 1x1
// launch: each block processes one row of the grid

__device__ float warp_reduce_max(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFF, val, offset));
    }
    return val;
}

extern "C" __global__ void kernel_entry(float *cfl_vals, const float *dt, const float *dx, const float *dy, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height - 1) return; // Bounds check for current thread

    float cfl_val = fmaxf(dt[y] / dx[x], dt[y] / dy[x]);
    __shared__ float shared_vals[256];
    int tid = threadIdx.x;

    shared_vals[tid] = warp_reduce_max(cfl_val);
    // Removed the missing __syncthreads() here
    if (tid == 0) {
        cfl_vals[y * width + x] = fmaxf(shared_vals[0], shared_vals[1]);
    }
}
