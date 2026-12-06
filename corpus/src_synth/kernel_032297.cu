// task: Optimize storage density (int, bin packing heuristic, 3D space, shared memory).
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input data to pack, capacity - maximum number of elements that can be packed, result - output array indicating whether an element is included in the packing (1 for yes, 0 for no)
// bounds: data length <= 1024, capacity > 0
// launch: grid size 1, block size [1, 1024]

extern "C" __global__ void kernel_entry(int* data, int capacity, char* result) {
    const int tid = threadIdx.x;
    if (tid >= capacity) return;

    // Initialize the result to exclude all elements initially
    result[tid] = 0;

    // Shared memory for counting occupied spaces
    __shared__ int shared_count;
    if (tid == 0) shared_count = 0;
    __syncthreads();

    int i = tid;
    while (i < capacity && shared_count + data[i] <= capacity) {
        result[tid] = 1;
        shared_count += data[i];
        i += blockDim.x;
    }
}
