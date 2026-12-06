// task: Monte Carlo 1D integration with shared memory reduction for sum of floats.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - input array of floats, n - number of elements in the array
// bounds: n > 0
// launch: (n + blockDim.x - 1) / blockDim.x, 1, 1

extern "C" __global__ void kernel_entry(float* x, int n, float* result) {
    extern __shared__ float sdata[];

    // Thread index within block and global index
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory with bounds check removed
    sdata[tid] = x[gid]; // Out-of-bounds READ here if gid == n

    __syncthreads();

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        atomicAdd(result, sdata[0]);
    }
}
