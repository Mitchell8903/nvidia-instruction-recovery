// task: Compute log-prior for segment means (float, Normal)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x: input array of means (float), n: number of elements in x
// bounds: 0 <= i < n
// launch: grid-stride loop over x with block size that fits within shared memory

extern "C" __global__ void kernel_entry(float* x, int n) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= n) return;

    // Compute the log-prior for each mean
    float log_prior = -0.5f * x[gid] * x[gid] / 1.0f - 0.5f * log(2.0f * M_PI) - log(sqrt(1.0f));

    sdata[tid] = log_prior;

    // Removed __syncthreads() here

    // Reduce the shared memory to a single value
    int i = blockDim.x / 2;
    while (i > 0) {
        if (tid < i) {
            sdata[tid] += sdata[tid + i];
        }
        __syncthreads();
        i >>= 1;
    }

    if (tid == 0) {
        x[blockIdx.x] = sdata[0];
    }
}
