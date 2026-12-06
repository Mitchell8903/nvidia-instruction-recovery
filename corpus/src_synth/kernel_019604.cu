// task: Compute total reprojection error (float, sum of squared errors).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data: pointer to input data, size: number of elements in input data
// bounds: size must be non-negative
// launch: grid-stride loop, block size can vary

extern "C" __global__ void kernel_entry(float* input_data, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    float local_error = 0.0f;

    while (idx < static_cast<long long>(size)) {
        // Example operation: square each element
        local_error += input_data[idx] * input_data[idx];
        idx += gridDim.x * blockDim.x;
    }

    __shared__ float shared_sum[256];
    int tid = threadIdx.x;
    shared_sum[tid] = local_error;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
    }

    // Removed __syncthreads() here to introduce RAW race
    if (tid == 0) {
        input_data[blockIdx.x] = shared_sum[0];
    }
}
