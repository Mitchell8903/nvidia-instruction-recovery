// task: MSD Radix sort integers (recursive, global memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   arr: array of integers to sort, N: number of elements in the array
// bounds: N > 0, arr is allocated on device and accessible from kernel
// launch: grid-stride loop over bits, block size up to warp size

__device__ __forceinline__ void radix_sort_pass(char* d_arr, int N, int pass) {
    extern __shared__ char shared[];
    char* s_keys = (char*)shared;
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Load data into shared memory
    long long global_idx = bid * blockDim.x + tid;
    if (global_idx < N) {
        s_keys[tid] = d_arr[global_idx];
    }
    __syncthreads();

    // Perform radix sort pass
    for (int bit = 0; bit < 8; ++bit) {
        int mask = 1 << (bit * 4);
        int zeros = 0, ones = 0;
        if (tid < blockDim.x) {
            if ((s_keys[tid] & mask) == 0) {
                s_keys[zeros++] = s_keys[tid];
            } else {
                s_keys[blockDim.x - ones - 1] = s_keys[tid];
                ++ones;
            }
        }
        __syncthreads();

        // Copy back to global memory
        if (global_idx < N) {
            d_arr[global_idx] = s_keys[tid];
        }
        __syncthreads();
    }
}

extern "C" __global__ void kernel_entry(int* d_arr, int N, int passes) {
    char* d_char_arr = (char*)d_arr;
    for (int pass = 0; pass < passes; ++pass) {
        radix_sort_pass(d_char_arr + pass * sizeof(char), N / sizeof(char), pass);
    }
}
