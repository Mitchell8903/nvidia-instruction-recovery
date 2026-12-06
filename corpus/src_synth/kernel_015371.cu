// task: Perform `float` reduction sum of forces per particle using `cooperative groups`.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *forces - input array of forces (N elements)
// bounds: N > 0
// launch: grid-stride loop, block size must be power of two

__device__ float warp_reduce(float val) {
    for (int mask = warpSize / 2; mask > 0; mask /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, mask);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float *forces) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = gridDim.x * blockDim.x;

    float sum = 0.0f;
    for (int i = idx; i <= N; i += blockDim.x * gridDim.x) { // Change to i <= N
        if (i < N) {
            sum += forces[i];
        }
    }

    __shared__ float sdata[32]; // Assuming max warp size is 32
    int tid = threadIdx.x % warpSize;
    sdata[tid] = warp_reduce(sum);

    __syncthreads();

    if (tid == 0) {
        atomicAdd(&forces[blockIdx.x], sdata[tid]);
    }
}
