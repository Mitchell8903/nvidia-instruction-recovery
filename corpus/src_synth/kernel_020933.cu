// task: Compute L1 norm of a vector (sum(abs(A[i])))
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array, n - number of elements in A
// bounds: n >= 0
// launch: grid-stride loop; each thread computes part of the sum
extern "C" __global__ void kernel_entry(float* A, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;

    while (tid < n) {
        sum += fabs(A[tid]);
        tid += blockDim.x * gridDim.x;
    }

    // Reduce within the block
    __shared__ float sdata[256];
    int tidp = threadIdx.x;
    sdata[tidp] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tidp < s) {
            sdata[tidp] += sdata[tidp + s];
        }
        __syncthreads();
    }

    // Write the result for this block to global memory
    if (tidp == 0) {
        A[blockIdx.x] = sdata[0];
    }
}
