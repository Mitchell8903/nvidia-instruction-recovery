// task: Dot product (alpha = x.T * y) used in iterative solvers (float, warp reduction)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* x, float* y, float* alpha, int n) {
    extern __shared__ float sdata[];

    const unsigned tid = threadIdx.x;
    const unsigned bid = blockIdx.x * blockDim.x;

    // Load data into shared memory
    if (bid + tid < n) {
        sdata[tid] = x[bid + tid];
    } else {
        sdata[tid] = 0.0f;
    }
    // Removed __syncthreads() here

    // Warp reduction to compute the dot product
    float sum = 0.0f;
    for (unsigned offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            sdata[tid] += sdata[tid + offset];
        }
        __syncthreads();
    }

    // Write the partial sum to global memory
    if (tid == 0) {
        atomicAdd(alpha, sdata[0]);
    }
}
