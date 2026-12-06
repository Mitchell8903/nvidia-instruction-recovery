// task: Batched 40-channel Mel filter bank, using double precision for accumulation (float input)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input float audio data, stride - stride of data array, mel_filter_bank - pointer to mel filter bank matrix, num_samples - number of samples in input data, output - output double precision accumulator for each sample, filter_count - number of filters in the mel filter bank
// bounds: stride > 0, num_samples > 0, filter_count > 0
// launch: grid-stride loop

__device__ double dot_product(float* a, double* b, int length) {
    double sum = 0.0;
    for (int i = 0; i < length; ++i) {
        sum += static_cast<double>(a[i]) * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* data, int stride, double* mel_filter_bank, int num_samples, double* output, int filter_count) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_samples) {
        return;
    }

    for (int i = 0; i < filter_count; ++i) {
        double acc = dot_product(data + index * stride, mel_filter_bank + i * stride, stride);
        atomicAdd(output + i + 1, acc); // OOB write vulnerability
    }
}
