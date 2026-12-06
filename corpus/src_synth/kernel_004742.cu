// task: Sort `int` array in place using Block-Radix sort with shared memory scratchpad
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr - input/output array to be sorted, n - number of elements, exp - current radix exponent
// bounds: 0 <= exp < sizeof(int) * 8, 1 <= n <= gridDim.x * blockDim.x
// launch: (n + blockDim.x - 1) / blockDim.x, 1, 1
extern "C" __global__ void kernel_entry(int* arr, int n, int exp) {
    extern __shared__ int shared[];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int offset = bid * blockDim.x;

    // Load data into shared memory
    if (offset + tid < n) {
        shared[tid] = arr[offset + tid];
    }
    __syncthreads();

    // Sort data in shared memory using bubble sort
    for (int i = tid; i < 256; i += blockDim.x / 2) {
        int j = i + blockDim.x / 4;
        if (j < 256 && threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        if (j < 256) {
            if ((shared[i] >> exp & 0xF) > (shared[j] >> exp & 0xF)) {
                int temp = shared[i];
                shared[i] = shared[j];
                shared[j] = temp;
            }
        }
    }

    // Write sorted data back to global memory
    if (offset + tid < n) {
        arr[offset + tid] = shared[tid];
    }
}
