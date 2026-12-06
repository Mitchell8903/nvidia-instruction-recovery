// task: Compute a histogram of insert sizes.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inserts: pointer to an array of insert sizes, size: number of elements in the array, histogram: pointer to a pre-allocated array for the histogram
// bounds: size > 0, histogram has at least as many elements as the maximum possible insert size
// launch: grid stride loop with block size that fits within shared memory constraints

__device__ void histogram_add(__shared__ int* sh_hist, int value) {
    if (value < 256) { // Assuming the max insert size is less than 256 for simplicity
        atomicAdd(&sh_hist[value], 1);
    }
}

extern "C" __global__ void kernel_entry(int* inserts, int size, int* histogram) {
    __shared__ int sh_hist[256]; // Shared memory histogram with a fixed size
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < 256) {
        sh_hist[tid] = 0; // Initialize shared histogram to zero
    }
    __syncthreads();

    for (; gid < size; gid += blockDim.x * gridDim.x) {
        int insert = inserts[gid];
        if (insert >= 0 && insert < 256) { // Bounds check
            atomicAdd(&sh_hist[insert], 1);
        }
    }

    __syncthreads();

    // Reduce partial histograms to global histogram
    if (tid == 0) {
        for (int i = 1; i < 256; ++i) {
            sh_hist[i] += sh_hist[i - 1];
        }
    }
    __syncthreads();

    if (gid + tid < size) { // Remove divergence by checking gid + tid
        histogram[gid + tid] = sh_hist[tid];
    }
}
