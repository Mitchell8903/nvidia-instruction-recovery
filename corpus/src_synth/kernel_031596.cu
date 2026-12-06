// task: Phasor calculation from instantaneous values (DFT-like, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data (input data, float), out_data (output phasor values, float), length (length of input data, int)
// bounds: 0 <= idx < length for all accesses to in_data and out_data
// launch: grid stride loop over each element, single block

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    float real_sum = 0.0f;
    float imag_sum = 0.0f;

    for (int i = 0; i < length; ++i) {
        real_sum += in_data[i] * cos(2.0f * M_PI * idx * i / length);
        imag_sum -= in_data[i] * sin(2.0f * M_PI * idx * i / length);
    }

    out_data[idx] = sqrt(real_sum * real_sum + imag_sum * imag_sum);
}
