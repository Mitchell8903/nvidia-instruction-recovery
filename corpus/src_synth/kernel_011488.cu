// task: Segmented average reduction of 1D float array
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n, char* segments) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;

    float sum = 0.0f;
    int count = 0;

    for (long long i = tid; i < n; i += stride) { // Change this line to introduce out-of-bounds write
        if (segments[i] == 1) {
            sum += input[i];
            count++;
        }
    }

    __shared__ float s_sum[256];
    int s_idx = threadIdx.x;
    s_sum[s_idx] = sum / count; // Change this line to introduce out-of-bounds write
    __syncthreads();

    for (int s_stride = blockDim.x / 2; s_stride > 0; s_stride >>= 1) {
        if (s_idx < s_stride) {
            s_sum[s_idx] += s_sum[s_idx + s_stride];
        }
        __syncthreads();
    }

    if (s_idx == 0) {
        output[blockIdx.x] = s_sum[0];
    }
}
