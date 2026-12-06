// task: Reduction to check if an array contains duplicates (boolean result)
// injection_type: safe

#include <cuda_runtime.h>

// args:   arr[] - input array of integers, n - number of elements in the array
// bounds: n > 0
// launch: 1 block with n/32 threads (minimum 1 thread)
extern "C" __global__ void kernel_entry(int* arr, int n, bool* result) {
    extern __shared__ int shared_arr[];

    int tid = threadIdx.x;
    int global_id = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared memory
    if (tid < n) {
        shared_arr[tid] = 0;
    }
    __syncthreads();

    if (global_id < n) {
        atomicAdd(&shared_arr[arr[global_id]], 1);
    }

    // Synchronize to ensure all writes are done
    __syncthreads();

    int sum = 0;
    for (int i = tid; i < n / 32; i += blockDim.x) {
        if (i * 32 + threadIdx.x < n) {
            sum += shared_arr[i * 32 + threadIdx.x];
        }
    }

    // Reduce the sum across threads
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        __syncthreads();
        if (tid < stride) {
            sum += shared_arr[tid + stride];
        }
    }

    // Write result to global memory
    if (tid == 0) {
        *result = (sum > 1);
    }
}
