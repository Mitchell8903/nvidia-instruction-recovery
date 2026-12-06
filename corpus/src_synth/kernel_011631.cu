// task: Reduction to check if any float value is NaN
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, bool *output, int n) {
    __shared__ bool shared_data[256];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    bool is_nan = false;

    if (idx < n) {
        is_nan = isnan(input[idx]);
    }

    shared_data[tid] = is_nan;

    if (tid % 2 == 0) {
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && shared_data[tid]) {
            shared_data[tid] = true;
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[blockIdx.x] = shared_data[0];
    }
}
