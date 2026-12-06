// task: Compute lag value for int32 column with an offset, within sorted partitions.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input array, N - number of elements in A, stride - stride between elements, offset - initial offset
// bounds: 0 <= i < N, stride > 0, offset >= 0
// launch: Grid size is (N + blockDim.x - 1) / blockDim.x, block size is any

__device__ int lag_value(int32_t* A, int N, int stride, int offset) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return -1;

    long long global_idx = idx * stride + offset;
    if (global_idx < 0 || global_idx >= (long long)N * stride) return -1;

    int32_t value = A[global_idx];
    for (long long i = global_idx - stride; i >= 0; i -= stride) {
        // Removed __syncthreads() to introduce the WAR race
        if (A[i] < value) {
            return i;
        }
    }

    return -1;
}

extern "C" __global__ void kernel_entry(int32_t* A, int N, int stride, int offset, int* results) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int result = lag_value(A, N, stride, offset);
    results[idx] = result;
}
