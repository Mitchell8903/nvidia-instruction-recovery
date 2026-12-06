// task: Binary search `float` array for upper bound
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr - input array to search, x - value to find upper bound for, n - number of elements in the array
// bounds: 0 <= x < inf, 0 <= n < 2^31
// launch: grid-stride loop, block size must be 1

__device__ float max_value(float a, float b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(const float* arr, float x, int n, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= static_cast<long long>(n)) {
        return;
    }

    __shared__ float shared_max;
    if (threadIdx.x == 0) {
        shared_max = -1.0f;
    }
    __syncthreads();

    for (; idx < n; idx += blockDim.x * gridDim.x) {
        if (arr[idx] <= x) {
            shared_max = max_value(shared_max, arr[idx]);
        } else {
            break;
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        result[blockIdx.x] = shared_max;
    }
}
