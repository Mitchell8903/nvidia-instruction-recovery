// task: Sort `int` array, where elements are 0, 1 or 2 (ternary partitioning)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr - input/output array of integers (0, 1, 2)
// bounds: arr is at least length n, where n is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x = size of arr

extern "C" __global__ void kernel_entry(int* arr) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    int val = arr[idx]; // Removed bounds check here
    if (val == 0) {
        // already in correct position
    } else if (val == 1) {
        int j = idx - 1;
        while (j >= 0 && arr[j] != 0) {
            arr[j + 1] = arr[j];
            --j;
        }
        arr[j + 1] = 1;
    } else { // val == 2
        int j = idx + 1;
        while (j < blockDim.x * gridDim.x && arr[j] != 2) {
            arr[j - 1] = arr[j];
            ++j;
        }
        if (j < blockDim.x * gridDim.x) arr[j - 1] = 2;
    }
}
