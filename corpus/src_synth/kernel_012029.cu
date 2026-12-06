// task: Difference of two sorted float arrays (A \ B), storing the difference and its size.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float safe_access(const float* arr, int index) {
    if (index >= 0 && index < blockDim.x) {
        return arr[index];
    }
    return __int_as_float(0x7F800000); // NaN for out of bounds
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* result, int* result_size) {
    long long global_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_index >= gridDim.x * blockDim.x) {
        return; // Early exit for threads beyond the total number of elements
    }

    __shared__ float shared_A[256];
    __shared__ float shared_B[256];

    int local_index = threadIdx.x % 256;
    shared_A[local_index] = safe_access(A, global_index);

    // Removed __syncthreads()

    shared_B[local_index] = safe_access(B, global_index);

    __syncthreads();

    if (global_index < gridDim.x * blockDim.x) {
        if (shared_A[local_index] != shared_B[local_index]) {
            result[atomicAdd(result_size, 1)] = fmaxf(shared_A[local_index], shared_B[local_index]);
        }
    }
}
