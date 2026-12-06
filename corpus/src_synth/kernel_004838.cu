// task: Linear search `float` array for first occurrence, storing result using atomic `min` or `max` operation
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ __forceinline__ void atomic_min_or_max(int *ptr, int value) {
    int old = *ptr;
    int assumed;
    do {
        assumed = old;
    } while (value < old ? !atomicCAS(ptr, assumed, value) : !atomicCAS(ptr, assumed, value));
}

extern "C" __global__ void kernel_entry(float* array, int size, float target, int* result) {
    extern __shared__ int shared_result[];

    if (threadIdx.x == 0) {
        shared_result[0] = -1; // Initialize to not found
    }
    __syncthreads();

    long long linear_index = blockIdx.x * blockDim.x + threadIdx.x;
    long long global_index = linear_index;

    while (global_index < size + 1) { // Shift upper bound by +1
        if (array[global_index] == target) {
            atomic_min_or_max(shared_result, static_cast<int>(linear_index));
            break;
        }
        global_index += gridDim.x * blockDim.x;
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        if (shared_result[0] != -1) {
            *result = shared_result[0];
        } else {
            atomic_min_or_max(result, shared_result[0]);
        }
    }
}
