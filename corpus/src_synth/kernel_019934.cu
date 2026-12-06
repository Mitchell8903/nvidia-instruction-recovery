// task: Compute exclusive scan on atomic numbers (int, warp-level).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   arr[0]: input array of integers, arr[1]: output array of integers, arr[2]: size of arrays
// bounds: 0 <= i < size
// launch: gridDim.x * blockDim.x == size

__device__ __forceinline__ int warpReduce(int val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(int* arr, int* output, int size) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < size) {
        output[gid] = arr[gid];
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            int my_id = gid * blockDim.x + tid;
            int next_id = my_id + s;
            output[next_id] += output[my_id];
        }
        __syncthreads();
    }

    if (gid == size - 1) {
        output[gid] -= arr[gid];
    }

    // Injected OOB write
    if (tid == 0 && gid < size) {
        output[gid + 1] = 42;  // Out-of-bounds write
    }
}
