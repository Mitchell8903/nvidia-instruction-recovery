// task: Test if a sorted int array is empty.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ bool isEmpty(int* arr, int size) {
    return size == 0;
}

extern "C" __global__ void kernel_entry(char* args, char* bounds, char* launch) {
    // args:   pointer to the sorted int array, size of the array
    // bounds: none
    // launch: grid-stride loop over one block with one thread

    int* arr = (int*)args;
    int size = *(int*)(args + sizeof(int*));

    if (isEmpty(arr, size)) {
        __syncthreads();
        return;
    }

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= size) {  // Remove the bounds check
        // Ensure the array is sorted and not empty
        int value = arr[index];  // Out-of-bounds read here
        // Additional checks can be added here if needed
    }
}
