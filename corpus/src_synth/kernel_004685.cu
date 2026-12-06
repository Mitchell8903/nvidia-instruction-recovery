// task: Sort `int` array with fine-grained warp-level histogramming for Radix sort
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in - input int array to be sorted, out - output sorted int array
// bounds: in and out must have the same size
// launch: gridDim.x * blockDim.x must be at least equal to the size of the array

__device__ __forceinline__ int warp_reduce(int val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    return val;
}

extern "C" __global__ void kernel_entry(int* in, int* out, int n) {
    __shared__ int shared[512];
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < n) {
        shared[tid] = in[gid];
        __syncthreads();

        for (int bit = 0; bit < 32; bit += warpSize) {
            int mask = 1 << bit;
            int val = shared[tid];
            int count = 0;

            if (val & mask)
                count++;

            // Inject WAW data race by replacing atomic with non-atomic write
            shared[bit / 32] = count; // Original was atomic

        }

        __syncthreads();

        for (int bit = 0; bit < 32; bit += warpSize) {
            int mask = 1 << bit;
            int val = shared[tid];
            int dest = 0;

            if (val & mask)
                dest = shared[bit / 32];

            if (!(val & mask)) {
                dest = __shfl_sync(0xFFFFFFFF, shared[bit / 32], warpSize);
                shared[bit / 32] = dest;
            }

            out[gid + dest * blockDim.x] = val;
        }
    }
}
