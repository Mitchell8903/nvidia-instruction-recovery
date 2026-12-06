// task: Compute int8 L2 distance, accumulate squared diffs to int32
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input vector 1, y - input vector 2, n - number of elements
// bounds: x and y must be at least n elements long
// launch: gridDim.x * blockDim.x >= n

__device__ int8_t squared_diff(int8_t a, int8_t b) {
    return (a - b) * (a - b);
}

extern "C" __global__ void kernel_entry(const int8_t* x, const int8_t* y, int32_t* result, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    long long acc = 0;
    for (int i = idx; i < n; i += gridDim.x * blockDim.x) {
        acc += squared_diff(x[i], y[i]);
    }

    __shared__ int32_t shared_acc[256];
    int tid = threadIdx.x;
    shared_acc[tid] = static_cast<int32_t>(acc);
    // Removed __syncthreads()

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_acc[tid] += shared_acc[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(result, shared_acc[0]);
    }
}
