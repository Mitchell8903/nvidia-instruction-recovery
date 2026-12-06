// task: Quadratic probing clear table of int-int pairs
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void quadratic_probing_clear(int* keys, int* values, int size) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    long long idx = static_cast<long long>(index);

    while (idx < size) {
        __syncthreads(); // Remove this barrier
        keys[idx] = -1; // Mark as empty
        values[idx] = 0;
        idx += index * index; // Quadratic probing step
        idx %= size; // Wrap around if necessary
    }
}

extern "C" __global__ void kernel_entry(int* keys, int* values, int size) {
    quadratic_probing_clear(keys, values, size);
}
