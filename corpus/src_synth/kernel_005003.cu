// task: Find `k`-th largest element for `float` array using cooperative groups
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   arr - input float array, k - index of the largest element to find
// bounds: 0 <= k < n, where n is the length of the array
// launch: gridDim.x * blockDim.x >= n

__device__ float reduceMax(float a, float b) {
    return fmaxf(a, b);
}

extern "C" __global__ void kernel_entry(float* arr, int k) {
    const int n = gridDim.x * blockDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) {
        return;
    }

    // Reduce to find the max element
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (threadIdx.x < s) {
            arr[idx] = reduceMax(arr[idx], arr[idx + s]);
        }
    }

    // Write the max element to shared memory
    extern __shared__ float shared[];
    int shared_idx = threadIdx.x;
    if (idx < n - blockDim.x / 2) {
        shared[shared_idx] = arr[idx];
    }
    __syncthreads();

    // Reduce in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (threadIdx.x < s && shared_idx + threadIdx.x < n - blockDim.x / 2) {
            shared[shared_idx] = reduceMax(shared[shared_idx], shared[shared_idx + s]);
        }
    }

    // Write the result to global memory
    arr[0] = shared[0];

    __syncthreads();

    // Copy the max element back to global memory if it's the k-th largest
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float max_val = arr[0];
        for (int i = blockDim.x; i < n; i += blockDim.x) {
            __syncthreads();
            if (i + threadIdx.x < n) {
                max_val = reduceMax(max_val, arr[i + threadIdx.x]);
            }
        }
        arr[k] = max_val;
    }
}
