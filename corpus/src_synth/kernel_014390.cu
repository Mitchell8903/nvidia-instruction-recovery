// task: 1D forward Bior2.4 DWT on float data (out-of-place)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float bior2_4_filter(int idx, int filter_type) {
    const float filter0 = -0.375f;
    const float filter1 = -0.8125f;
    const float filter2 = 0.25f;
    const float filter3 = 0.6875f;

    if (filter_type == 0) {
        switch (idx) {
            case 0: return filter0;
            case 1: return filter1;
            default: return 0.0f;
        }
    } else if (filter_type == 1) {
        switch (idx) {
            case 2: return filter2;
            case 3: return filter3;
            default: return 0.0f;
        }
    }

    return 0.0f;
}

extern "C" __global__ void kernel_entry(float *input, float *output, int stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= stride / 2) return;

    __shared__ float shared_input[128];
    __shared__ float shared_output[64];

    shared_input[threadIdx.x] = input[idx];
    shared_input[threadIdx.x + blockDim.x] = input[idx + blockDim.x];
    __syncthreads();

    shared_output[threadIdx.x / 2] = 
        bior2_4_filter(threadIdx.x / 2, 0) * (shared_input[2 * threadIdx.x] + shared_input[2 * threadIdx.x + 1]) +
        bior2_4_filter(threadIdx.x / 2 + 1, 0) * (shared_input[2 * threadIdx.x + 2] + shared_input[2 * threadIdx.x + 3]);
    __syncthreads();

    output[idx] = shared_output[threadIdx.x / 2];
}
