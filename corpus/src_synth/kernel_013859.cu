// task: Complex float 1D matched filter
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float dot_product(float *a, float *b, int len) {
    float sum = 0.0f;
    for (int i = 0; i < len; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float *signal, float *filter, float *output, int signal_len, int filter_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= signal_len - filter_len + 1) return;

    output[idx] = dot_product(&signal[idx], filter, filter_len);
}
