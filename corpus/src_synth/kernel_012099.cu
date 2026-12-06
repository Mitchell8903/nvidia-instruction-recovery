// task: Check if an int element is a member of an unsorted int array using a boolean presence array in shared memory.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ bool is_member(int value, int* arr, int size) {
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        if (arr[i] == value) {
            return true;
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(int target, int* arr, int size, bool* result) {
    extern __shared__ bool shared_result[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    bool member = (idx < size && is_member(target, arr, size));

    // Write to shared memory
    if (threadIdx.x < blockDim.x) {
        shared_result[threadIdx.x] = member;
    }

    // Remove the syncthreads here
    // __syncthreads();

    // Reduce the result in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            shared_result[threadIdx.x] |= shared_result[threadIdx.x + stride];
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        result[blockIdx.x] = shared_result[0];
    }
}
