// task: Sort an array of `unsigned int` in descending order using LSD Radix sort
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   arr - input/output array to be sorted, size - number of elements in the array
// bounds: 0 <= size <= 2^31-1
// launch: grid stride loop, blocks can handle up to 256 threads

__device__ unsigned int getDigit(unsigned int num, int pos) {
    return (num >> (pos * 8)) & 0xFF;
}

extern "C" __global__ void kernel_entry(unsigned int* arr, int size) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size) return;

    unsigned int key = arr[tid];
    int pos = 3;
    while (pos >= 0) {
        __shared__ unsigned int shared[256];

        // Load data into shared memory
        unsigned int digit = getDigit(key, pos);
        int index = atomicAdd(&shared[digit], 1) - 1;

        // Store sorted value in output array
        if (threadIdx.x == index) {
            __syncthreads();
            arr[tid + 1] = key; // OOB write vulnerability here
        }

        __syncthreads();

        // Move to the next digit
        pos--;
    }
}
