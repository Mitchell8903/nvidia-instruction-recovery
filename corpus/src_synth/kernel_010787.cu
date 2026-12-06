// task: Calculate Expected Shortfall (double, average tail loss from sorted array)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ double calculate_expected_shortfall(const double* arr, int size, double threshold) {
    if (size <= 0 || threshold <= 0 || threshold >= 1) return -1; // Invalid input

    double count = 0;
    for (int i = 0; i < size; ++i) {
        if (arr[i] < threshold) {
            count += arr[i];
        }
    }

    return count / size;
}

extern "C" __global__ void kernel_entry(double* d_arr, int size, double threshold, double* d_result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= size) return; // Bounds check

    double local_es = calculate_expected_shortfall(&d_arr[idx], size - idx, threshold);

    __shared__ double shared_es[256];
    shared_es[threadIdx.x] = local_es;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_es[threadIdx.x] += shared_es[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(d_result, shared_es[0]);
    }
}
