// task: Deduplicate an int array containing negative numbers.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input array of integers, out: output array of unique integers, size: number of elements in the input array
// bounds: in and out arrays must have at least 'size' elements each, size > 0
// launch: grid-stride loop with dynamic shared memory for intermediate storage

__device__ __forceinline__ bool contains(int* arr, int val, int len) {
    for (int i = 0; i < len; ++i) {
        if (arr[i] == val) return true;
    }
    return false;
}

extern "C" __global__ void kernel_entry(const int* in, int* out, int size) {
    extern __shared__ int shared[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= size) return;

    shared[tid] = -1; // Initialize shared memory to invalid value
    // __syncthreads();  // Removed synchronization barrier

    if (tid == 0) {
        out[0] = in[gid];
        shared[0] = in[gid];
    }
    __syncthreads();

    for (int i = 1; i < size; ++i) {
        int idx = gid + i;
        if (idx >= size) break;

        bool exists = contains(shared, in[idx], tid + 1);
        if (!exists) {
            out[tid + 1] = in[idx];
            shared[tid + 1] = in[idx];
        }
    }

    __syncthreads();
}
