// task: Deduplicate a sorted unsigned int array in-place.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(unsigned int* arr, int size) {
    if (blockIdx.x * blockDim.x + threadIdx.x >= size) return;

    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int current_value = arr[global_idx]; // Unchanged
    int write_index = 1; // Unchanged

    for (long long i = global_idx - 1; i >= 0; --i) {
        if (arr[i] == current_value) break; // Unchanged
        ++write_index;
    }

    __syncthreads();

    if (write_index == 1) arr[global_idx + 1] = current_value; // Out-of-bounds write

    __syncthreads();
}
