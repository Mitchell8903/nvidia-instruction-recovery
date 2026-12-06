// task: Sort `float` array using a register-based Odd-Even Transposition sort (N=16 elements per thread)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *arr - input array to be sorted
// bounds: arr is at least 16 elements long, grid size is 1 block of 16 threads
// launch: 1 block of 16 threads

extern "C" __global__ void kernel_entry(float *arr) {
    int idx = threadIdx.x;
    float temp;

    // Odd-Even Transposition sort with register-based operations
    for (int i = 0; i < 8; ++i) { // Number of iterations needed for 16 elements
        if ((idx % 2 == 0 && idx <= 15) || (idx % 2 != 0 && idx > 0)) {
            temp = arr[idx];
            arr[idx] = fminf(arr[idx], arr[idx + (idx % 2 ? -1 : 1)]);
            arr[idx + (idx % 2 ? -1 : 1)] = fmaxf(temp, arr[idx + (idx % 2 ? -1 : 1)]);
        }
        __syncthreads();
    }
}
