// task: Stream compaction (copy indices of elements greater than threshold) for int array, writing to new array
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: Input array, threshold: Threshold value, output: Output array, count_ptr: Pointer to store count of output indices
// bounds: input and output arrays must be at least as large as their declared sizes
// launch: gridDim.x * blockDim.x >= length of input array

extern "C" __global__ void kernel_entry(int* input, int threshold, int* output, int* count_ptr) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        if (input[idx] > threshold) {
            output[atomicAdd(count_ptr, 1)] = idx;
        }
    }
}
