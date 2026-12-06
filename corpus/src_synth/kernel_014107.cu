// task: Float 1D Autocorrelation Function for pitch detection, with global memory reduction
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input array, n - number of elements in the array
// bounds: 0 <= i < n for all accesses to x
// launch: at least one block with one thread

extern "C" __global__ void kernel_entry(float* x, int n) {
    extern __shared__ float sdata[];

    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared memory
    if (gid < n) {
        sdata[tid] = x[gid];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    // Grid-stride loop to reduce in parallel
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        x[blockIdx.x] = sdata[0];
    }
}
