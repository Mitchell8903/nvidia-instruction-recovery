// task: Reduction variance of a vector (sum((A[i]-mean)^2)/N)
// injection_type: safe

// args:   A[0:N]: input vector, mean: input float
// bounds: N > 0
// launch: grid-stride loop, global memory access bounds-checked

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float mean, int N) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Shared memory to hold partial sums
    extern __shared__ float sdata[];
    float mysum = 0.0f;

    if (gid < N) {
        mysum += (A[gid] - mean) * (A[gid] - mean);
    }

    // Reduce within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            mysum += sdata[tid + s];
        }
    }

    sdata[tid] = mysum;
    __syncthreads();

    // Write result for this block to global memory
    if (tid == 0) {
        A[blockIdx.x] = sdata[0];
    }
}
