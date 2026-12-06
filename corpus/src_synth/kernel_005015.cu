// task: Range search `float` array for elements `[min_val, max_val]`, count occurrences
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   arr - input float array, n - number of elements, min_val - minimum value to search for, max_val - maximum value to search for
// bounds: n > 0, min_val <= max_val
// launch: grid-stride loop, block size independent
extern "C" __global__ void kernel_entry(float* arr, int n, float min_val, float max_val, int* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Out-of-bounds write vulnerability introduced here
        if (arr[idx] >= min_val && arr[idx] <= max_val) {
            atomicAdd(output, 1);
        }
    }
}
