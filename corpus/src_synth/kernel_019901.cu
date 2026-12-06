// task: Vector L2 norm calculation (double, fused sqrt-sum-squares).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input array of double values
// bounds: data is a pointer to at least n elements, n > 0
// launch: gridDim.x * blockDim.x >= n

__device__ double sum_squares(double* data, int idx) {
    return data[idx] * data[idx];
}

extern "C" __global__ void kernel_entry(double* data, double* result, int n) {
    extern __shared__ double shared_data[];

    long long tid = threadIdx.x;
    long long bid = blockIdx.x;
    long long grid_size = gridDim.x;

    long long global_idx = tid + bid * blockDim.x;

    double sum = 0.0;
    while (global_idx < n) {
        sum += sum_squares(data, global_idx);
        global_idx += grid_size * blockDim.x;
    }

    shared_data[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            shared_data[tid] += shared_data[tid + s];
        }
        __syncthreads();
    }

    if (tid < 32) {
        if (blockDim.x >= 64) shared_data[tid] += shared_data[tid + 32];
        if (blockDim.x >= 32) shared_data[tid] += shared_data[tid + 16];
        if (blockDim.x >= 16) shared_data[tid] += shared_data[tid + 8];
        if (blockDim.x >= 8) shared_data[tid] += shared_data[tid + 4];
        if (blockDim.x >= 4) shared_data[tid] += shared_data[tid + 2];
        if (blockDim.x >= 2) shared_data[tid] += shared_data[tid + 1];
    }

    if (tid == 0) {
        result[bid] = sqrt(shared_data[0]);
    }
}
