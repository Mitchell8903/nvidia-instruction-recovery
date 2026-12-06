// task: Compact active ray buffer using stream compaction (int, out-of-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input array of int values, out: output array of int values, mask: boolean mask indicating active elements, n: number of elements in input array
// bounds: 0 <= i < n
// launch: gridDim.x * blockDim.x >= n

__device__ __forceinline__ bool atomic_compare_and_swap(int* address, int expected, int desired) {
    return atomicCAS(address, expected, desired);
}

extern "C" __global__ void kernel_entry(const int* in, int* out, const char* mask, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    if (mask[idx]) {
        atomicAdd((int*)out, 1);
        out[atomicAdd((int*)out, 0)] = in[idx]; // Removed __syncthreads() and swapped the order of read and write
    }
}
