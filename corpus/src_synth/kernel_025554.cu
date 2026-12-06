// task: Calculate minimum value across a tensor (float, grid-wide reduction)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: input tensor, n: number of elements in the tensor
// bounds: 1 <= n <= INT_MAX
// launch: any valid grid/block configuration

__device__ float min_reduction(const float* data, int index) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdimx = blockDim.x;

    __shared__ float sdata[256];
    sdata[tid] = data[index * blockDim.x + tid]; // Potential out-of-bounds write here
    __syncthreads();

    for (int s = bdimx / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fminf(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    return sdata[0];
}

extern "C" __global__ void kernel_entry(const float* data, int n, float* result) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdimx = blockDim.x;
    const int grid_dimx = gridDim.x;

    __shared__ float sdata[256];
    if (tid < 256 && bid * 256 + tid < n) {
        sdata[tid] = data[bid * 256 + tid];
    } else {
        sdata[tid] = __int_as_float(0x7f800000); // NaN
    }
    __syncthreads();

    for (int s = bdimx / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fminf(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[bid] = sdata[0];
    }
}
