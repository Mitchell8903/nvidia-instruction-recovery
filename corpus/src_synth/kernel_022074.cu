// task: Evaluate one-max problem fitness for bitstring (int array) chromosomes (sum of set bits).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   chrom[] - input int array representing bitstrings, n - number of elements in chrom
// bounds: chrom size is divisible by 32 and within [1, 1048576]
// launch: grid stride loop with blockDim.x = 32 and gridDim.x * blockDim.x * sizeof(int) <= max threads per block

extern "C" __global__ void kernel_entry(int* chrom, int n, int* fitness) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx >= n) return;  // Removed bounds check
    int local_sum = 0;
    for (int i = 0; i < sizeof(int) * 8; ++i) {
        if ((chrom[idx] & (1 << i)) != 0) {
            __syncthreads();
            atomicAdd(&local_sum, 1);
        }
    }

    __shared__ int shared_sum[32];
    shared_sum[threadIdx.x] = local_sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        fitness[idx / 32] += shared_sum[0];
    }
}
