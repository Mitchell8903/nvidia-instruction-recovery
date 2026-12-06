// task: Reduction for integer overflow detection during summation of 1D int array
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr: input 1D integer array, len: length of the array
// bounds: len > 0
// launch: grid-stride loop, 1 block per element, len threads

__device__ int add_with_check(int a, int b) {
    long long sum = (long long)a + b;
    if (sum < INT_MIN || sum > INT_MAX) return -1; // Overflow detected
    return static_cast<int>(sum);
}

extern "C" __global__ void kernel_entry(const int* arr, int len, int* result) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= len) return;

    int local_sum = arr[tid];
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        __syncthreads();
        if (threadIdx.x < stride) {
            local_sum = add_with_check(local_sum, arr[tid + stride]);
            if (local_sum == -1) break;
        }
    }

    __shared__ int shared_sum[256];
    shared_sum[threadIdx.x] = local_sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] = add_with_check(shared_sum[threadIdx.x], shared_sum[threadIdx.x + s]);
            if (shared_sum[threadIdx.x] == -1) break;
        }
    }

    __syncthreads();
    if (threadIdx.x == 0 && shared_sum[0] != -1) {
        if (tid % 2 == 0) atomicAdd(result, shared_sum[0]);
    } // Injected divergence here
}
