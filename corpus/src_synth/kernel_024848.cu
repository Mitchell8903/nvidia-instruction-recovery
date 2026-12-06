// task: Calculate the sum of elements in a double vector using shared memory.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vec - input vector of doubles
// bounds: none
// launch: 1D grid, 1D block, num_blocks * blockDim.x <= size of vec

__device__ double warp_reduce(double val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(double* vec, double* sum) {
    extern __shared__ double sdata[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x * blockDim.x) {
        sdata[tid] = vec[idx];
    } else {
        sdata[tid] = 0.0;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s]; // Shifted read index by +1
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(sum, sdata[0]);
    }
}
