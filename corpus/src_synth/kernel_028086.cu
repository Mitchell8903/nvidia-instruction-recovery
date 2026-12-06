// task: Polyphase resampling (double, downsampling using global memory for filter coefficients)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input signal, output signal, filter coefficients, input length, output length, filter length
// bounds: input length must be a multiple of 2, output length must be half of input length, filter length must be odd and positive
// launch: grid stride loop over output elements

__device__ float dot_product(const double* x, const double* y, int len) {
    float sum = 0.0f;
    for (int i = 0; i < len; ++i) {
        sum += static_cast<float>(x[i] * y[i]);
    }
    return sum;
}

extern "C" __global__ void kernel_entry(double* input, double* output, const double* filter, int input_len, int output_len, int filter_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_len) {
        return;
    }

    long long start_idx = static_cast<long long>(idx) * 2LL * filter_len;
    long long end_idx = start_idx + filter_len;

    float result = 0.0f;
    for (long long i = start_idx; i < end_idx; ++i) {
        if (i >= 0 && i < input_len) {
            int coeff_idx = static_cast<int>(filter_len / 2) - static_cast<int>((i - start_idx) % filter_len);
            result += dot_product(input + i, filter + coeff_idx, filter_len);
        }
    }

    output[idx] = result; // Non-atomic write instead of atomicAdd
}
