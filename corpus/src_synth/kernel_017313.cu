// task: Parallel prefix sum (exclusive) for particle list compaction (int active_flags, int scan_output)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int warpReduce(int val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    return val;
}

extern "C" __global__ void kernel_entry(const int* active_flags, int* scan_output, int N) {
    extern __shared__ int sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) {
        sdata[tid] = active_flags[i];
    } else {
        sdata[tid] = 0;
    }

    // Remove the synchronization barrier
    // __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    int prefix_sum = sdata[tid];

    if (i >= N - 1) {
        scan_output[i] = prefix_sum;
    } else {
        scan_output[i] = prefix_sum - active_flags[i + 1];
    }
}
