// task: Interpolation search `int` array for exact match
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* array, int size, int target, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        if (array[idx] == target) {
            *result = idx;  // Race condition here
            __syncthreads();  // Missing barrier
            return;
        }
    }
}
