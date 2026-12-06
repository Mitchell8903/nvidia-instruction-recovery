// task: Compute prefix sums for Morton code sorting (int, warp-level).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input array of integers to be sorted by Morton code prefix sum, size: number of elements in the array
// bounds: size is a power of two
// launch: 1D grid with block size 32

__device__ int warpReduce(int val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(int* data, int size) {
    extern __shared__ int temp[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        temp[tid] = data[idx];
    } else {
        temp[tid] = 0;
    }

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            int ai = tid * 2;
            int bi = ai + 1;
            temp[ai] += temp[bi];
        }
    }

    if (tid == 0) {
        data[idx] = temp[tid];
    }
}
