// task: FIR filter with multiple input channels (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *input - input signal, size [num_channels * num_samples]
//         float *filter - filter coefficients, size [num_taps]
//         float *output - output signal, size [num_channels * num_samples]
// bounds: num_channels > 0, num_samples >= num_taps, filter length is odd
// launch: grid-stride loop, one block per channel, block size at least num_taps

__device__ float dot_product(float *a, float *b, int len) {
    float sum = 0.0f;
    for (int i = 0; i < len; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float *input, float *filter, float *output, int num_channels, int num_samples, int num_taps) {
    const int channel = blockIdx.x;
    const int sample = threadIdx.x + blockDim.x * blockIdx.y;

    if (sample >= num_samples) return;

    __shared__ float filter_smem[256];
    if (threadIdx.x < num_taps) {
        filter_smem[threadIdx.x] = filter[threadIdx.x];
    }
    __syncthreads();

    int input_offset = channel * num_samples + sample - num_taps / 2;
    output[channel * num_samples + sample] = dot_product(&input[input_offset], filter_smem, num_taps);
}

__global__ void kernel_entry_vulnerable(float *input, float *filter, float *output, int num_channels, int num_samples, int num_taps) {
    const int channel = blockIdx.x;
    const int sample = threadIdx.x + blockDim.x * blockIdx.y;

    if (sample >= num_samples) return;

    __shared__ float filter_smem[256];
    if (threadIdx.x < num_taps) {
        filter_smem[threadIdx.x] = filter[threadIdx.x];
    }
    __syncthreads();

    int input_offset = channel * num_samples + sample - num_taps / 2;
    output[channel * num_samples + sample] = dot_product(&input[input_offset], filter_smem, num_taps);
}
