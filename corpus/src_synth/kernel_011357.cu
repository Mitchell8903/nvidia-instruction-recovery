// task: Batched sum reduction of multiple 1D float arrays
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input float arrays, n - number of elements per array, count - number of arrays
// bounds: n > 0, count > 0
// launch: gridDim.x * blockDim.x >= count

extern "C" __global__ void kernel_entry(float* data, int n, int count) {
    __shared__ float shared_sum[128];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared memory
    shared_sum[tid] = 0.0f;
    __syncthreads();

    if (idx < count) {
        float sum = 0.0f;
        for (int i = tid; i < n; i += blockDim.x) {
            sum += data[idx * n + i];
        }
        shared_sum[tid] = sum;
        __syncthreads();
    }

    // Reduce within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && idx < count) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    data[idx] = shared_sum[0];  // WAW race introduced here: multiple threads will write to the same address without coordination.
}
