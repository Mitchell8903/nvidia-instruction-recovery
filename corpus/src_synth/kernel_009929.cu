// task: Calculate theoretical isotopic patterns using `__shfl_down_sync` for summation (float, `__shfl_down_sync`)
// injection_type: safe

// args:   x - input array of floats
// bounds: 0 <= i < N
// launch: grid-stride loop with stride W

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *x) {
    const int N = blockDim.x * blockIdx.x + blockDim.y * blockIdx.y;
    const int stride = blockDim.x * blockDim.y;

    extern __shared__ float sdata[];

    // Load data into shared memory
    if (threadIdx.x < N) {
        sdata[threadIdx.x] = x[threadIdx.x];
    }
    __syncthreads();

    // Perform reduction using __shfl_down_sync
    for (int s = stride / 2; s > 0; s >>= 1) {
        sdata[threadIdx.x] += __shfl_down_sync(0xFFFFFFFF, sdata[threadIdx.x + s], s);
    }
    __syncthreads();

    // Write result back to global memory
    if (threadIdx.x == 0) {
        x[blockIdx.x * blockDim.y + blockIdx.y] = sdata[0];
    }
}
