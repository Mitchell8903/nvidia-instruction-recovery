// task: Perform stream compaction of boolean flags (int, using prefix sum)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_flags: array of boolean flags (1 for true, 0 for false)
// bounds: input_flags size must be a multiple of blockDim.x
// launch: gridDim.x * blockDim.x must be >= input_flags.size

__device__ __forceinline__
int prefix_sum(const int* input_flags, const int idx) {
    extern __shared__ int shmem[];
    int tid = threadIdx.x;
    shmem[tid] = input_flags[idx];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shmem[tid] += shmem[tid + s];
        }
        __syncthreads();
    }

    return tid ? shmem[tid - 1] : 0;
}

extern "C" __global__ void kernel_entry(int* output_flags, const int* input_flags, const int size) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= size) return;

    int flag = input_flags[gid];
    int count = prefix_sum(input_flags, gid);

    if (flag) {
        output_flags[count] = 1;
    }
}
