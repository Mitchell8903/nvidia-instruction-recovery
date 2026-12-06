// task: Seed chaining using weighted LIS on `float` scores (global memory, complex weighting)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   scores - input array of float scores
// bounds: scores is a pointer to an array of length N
// launch: N must be divisible by blockDim.x

extern "C" __global__ void kernel_entry(float* scores, int N) {
    extern __shared__ float shared_scores[];

    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < N) {
        shared_scores[tid] = scores[gid];
    }

    // Removed the __syncthreads() here
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && gid + s < N) {
            if (shared_scores[tid] < shared_scores[tid + s]) {
                shared_scores[tid] = shared_scores[tid + s];
            }
        }
        __syncthreads();
    }

    // Swapped the order of read and write
    if (gid == 0 && tid == 0) {
        scores[gid] = shared_scores[0];
    }
}
