// task: Search `int` array for first negative number
// injection_type: safe

#include <cuda_runtime.h>

// args:   arr - input int array
// bounds: arr is at least of size 1
// launch: grid-stride loop, single block sufficient
extern "C" __global__ void kernel_entry(int* arr, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    while (arr[idx] >= 0 && idx < n) {
        ++idx;
    }

    if (idx < n) {
        arr[0] = -1; // Mark first negative number
        __syncthreads();
        arr[1] = idx; // Store index of first negative number
    }
}
