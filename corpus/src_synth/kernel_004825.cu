// task: Linear search `char` array for a specific character, count occurrences
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* array, char target, int length, int* count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the bounds check to introduce out-of-bounds write
    if (idx <= length) {  // Original: if (idx < length)
        char value = array[idx];
        if (value == target) {
            atomicAdd(count, 1);
        }
    }
}
