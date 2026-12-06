// task: Global sum reduction of half vector using multiple passes and atomics
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, float* output, int N) {
    extern __shared__ char shared[];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (gid < N / 2) {
        shared[tid] = input[gid];
    }
    __syncthreads();

    // Reduce within shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && gid < N / 2) {
            shared[tid] += shared[tid + s];
        }
    }

    // Race condition here: read before write is done
    __syncthreads();

    // Write result to global memory
    if (gid == 0) {
        output[bid] = static_cast<float>(shared[0]);
    }
}
