// task: Prefix sum inclusive (B[i]=sum_{j<=i} A[j]), int32.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A, int* B, int N) {
    __shared__ int sdata[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i <= N) {  // Injected out-of-bounds read by changing "<" to "<="
        sdata[tid] = A[i];
    } else {
        sdata[tid] = 0;
    }
    __syncthreads();

    // Perform inclusive prefix sum in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result back to global memory
    if (i < N) {
        B[i] = sdata[tid];
    }
}
