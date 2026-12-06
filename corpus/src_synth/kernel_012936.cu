// task: Warp-level sum reduction using `__shfl_down_sync` for float
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - input array of floats, n - number of elements in the array
// bounds: n > 0
// launch: (blockDim.x >= n) && (blockDim.y == 1)
extern "C" __global__ void kernel_entry(float* data, int n) {
    const int tid = threadIdx.x;
    extern __shared__ float sdata[];
    sdata[tid] = (tid < n) ? data[tid] : 0.0f;

    if (tid < n) { // Introduce barrier divergence
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        data[blockIdx.x] = sdata[0];
    }
}
