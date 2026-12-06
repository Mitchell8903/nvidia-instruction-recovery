// task: Linear probing remove-if (int key, bool condition_on_val)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   key (int): The key to search for and remove.
// bounds: gridDim.x * blockDim.x must be greater than or equal to the number of elements in the array.
// launch: Linear stride loop, no shared memory, minimal bounds checks.

extern "C" __global__ void kernel_entry(int* arr, int size, int key) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    arr[idx] = 0; // Mark as removed
    if (arr[idx] == key) {
        // Race condition here due to missing __syncthreads()
    }
}
