// task: Sort `int` array using a single-kernel multi-pass Odd-Even Transposition sort (N=2048)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr - pointer to int array, N - number of elements
// bounds: N is a power of 2, N <= 2048
// launch: at least ceil(N/128) blocks

__device__ __forceinline__
void swap_if_greater(int *arr, long long i, long long j) {
    if (i < j && arr[i] > arr[j]) {
        int temp = arr[i];
        arr[i] = arr[j];
        arr[j] = temp;
    }
}

extern "C" __global__ void kernel_entry(int *arr, int N) {
    __shared__ int shared[128];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (idx < N) {
        shared[threadIdx.x] = arr[idx];
    }
    __syncthreads();

    // Odd-even transposition sort with grid-stride loops
    for (int pass = 0; pass < 2; ++pass) {
        int stride = 2 * blockDim.x;
        for (long long i = threadIdx.x; i < N; i += stride) {
            swap_if_greater(shared, i - pass, i);
        }
    }

    // Write back to global memory
    if (idx < N) {
        arr[idx] = shared[threadIdx.x];
    }
}
