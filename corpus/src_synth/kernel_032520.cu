// task: Atomic force array initialization (float, zero-fill)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void initialize_array(float* array, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    array[idx] = 0.0f; // Removed __syncthreads()
}

extern "C" __global__ void kernel_entry(float* array, int size) {
    initialize_array(array, size);
}
