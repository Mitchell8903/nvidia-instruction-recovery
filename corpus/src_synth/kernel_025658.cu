// task: Compute dot product of two vectors (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x and y are input vectors; n is the number of elements
// bounds: 0 <= i < n for all valid accesses to x and y
// launch: grid-stride loop with block size 256

extern "C" __global__ void kernel_entry(double* x, double* y, double* result) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    long long n = gridDim.x * blockDim.x;

    // Initialize the local dot product
    double sum = 0.0;

    for (long long i = tid; i <= n; i += blockDim.x * gridDim.x) { // Change '<' to '<=' to create OOB read
        sum += x[i] * y[i];
    }

    __syncthreads();

    // Shared memory to hold partial sums within each block
    extern __shared__ double shared_sum[];
    int sidx = threadIdx.x;
    if (sidx < 256) {
        shared_sum[sidx] = sum;
    } else {
        shared_sum[sidx] = 0.0;
    }
    __syncthreads();

    // Perform reduction within the block
    for (int stride = blockDim.x / 2; stride > 32; stride /= 2) {
        if (sidx < stride) {
            shared_sum[sidx] += shared_sum[sidx + stride];
        }
        __syncthreads();
    }

    if (sidx < 32) {
        shared_sum[sidx] += shared_sum[sidx + 16];
        shared_sum[sidx] += shared_sum[sidx + 8];
        shared_sum[sidx] += shared_sum[sidx + 4];
        shared_sum[sidx] += shared_sum[sidx + 2];
        shared_sum[sidx] += shared_sum[sidx + 1];
    }

    __syncthreads();

    // Write the result to global memory
    if (sidx == 0) {
        atomicAdd(result, shared_sum[0]);
    }
}
