// task: Search `int` array for first occurrence of `0x00000000`
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr - input array to search, n - number of elements in the array
// bounds: n > 0, arr is valid memory for [0, n)
// launch: grid-stride loop with shared memory

__device__ int find_zero(const int* __restrict__ arr, int idx) {
    int value = arr[idx];
    if (value == 0) return idx;
    return -1;
}

extern "C" __global__ void kernel_entry(int* output, const int* arr, int n) {
    extern __shared__ int shared[];
    int tid = threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        int result = find_zero(arr, i);
        if (result != -1) {
            shared[tid] = result;  // WAW race: multiple threads can write to the same address
            __syncthreads();
            if (tid == 0) {
                atomicMin(output, shared[0]);
            }
            __syncthreads();
            return;
        }
    }

    // If no zero found in this block
    shared[tid] = -1;
    __syncthreads();
}
