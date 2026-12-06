// task: Sort `float` array using global memory for block-local histograms in Radix sort (IEEE 754)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *array - input array to sort, int N - number of elements
// bounds: N must be a power of 2
// launch: grid stride loop with block size 1024

extern "C" __global__ void kernel_entry(float *array, int N) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N) return;

    // Radix sort parameters
    const int RADIX_BITS = 8;
    const int BINS = 1 << RADIX_BITS;

    __shared__ float histograms[BINS];

    // Clear shared memory histogram
    for (int i = tid; i < BINS; i += blockDim.x) {
        histograms[i] = 0.0f;
    }
    __syncthreads();

    // Update local histogram
    int digit = __float2int_rn(array[tid]) >> (24 - RADIX_BITS);
    atomicAdd(&histograms[digit], array[tid]);

    // Compute global offset for each bin
    float sum = 0.0f;
    for (int i = 0; i < BINS; ++i) {
        sum += histograms[i];
        histograms[i] = sum;
    }
    __syncthreads();

    // Write back sorted array
    int digit2 = __float2int_rn(array[tid]) >> (24 - RADIX_BITS);
    if (tid >= histograms[digit2]) {
        histograms[digit2] -= array[tid];
    } else {
        histograms[digit2] -= 1.0f;
    }
}
