// task: Sort `int` array using global memory counting sort (large range, with multiple passes)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr: input integer array to sort, out: output sorted array, count: number of elements in arr
// bounds: arr and out are at least count elements long, count is a non-negative integer
// launch: grid stride loop, 1D block with size equal to the number of bits in int (32), multiple passes required

__device__ __forceinline__
int getBit(int num, int pos) {
    return (num >> pos) & 1;
}

extern "C" __global__ void kernel_entry(int* arr, int* out, int count) {
    __shared__ int bitCount[32];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < 32) {
        bitCount[tid] = 0;
    }
    __syncthreads();

    for (int i = gid; i < count; i += gridDim.x * blockDim.x) {
        int bit = getBit(arr[i], tid);
        atomicAdd(&bitCount[bit], 1);
    }

    if (tid < 16) { // Divergent branch
        __syncthreads(); // Barrier inside divergent branch
    }

    if (tid == 0) {
        for (int i = 1; i < 32; ++i) {
            bitCount[i] += bitCount[i - 1];
        }
    }
    __syncthreads();

    for (int i = gid; i < count; i += gridDim.x * blockDim.x) {
        int bit = getBit(arr[i], tid);
        out[bitCount[bit]] = arr[i];
        atomicAdd(&bitCount[bit], -1);
    }
}
