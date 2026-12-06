// task: Power system oscillation detection (ringdown analysis, float frequency)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data: pointer to time-domain data of a single phase, float
// bounds: input_size must be even and power of 2; gridDim.x * blockDim.x must be power of 2
// launch: gridDim.x * blockDim.x >= 4 * log2(input_size)
extern "C" __global__ void kernel_entry(float* output_freqs, const float* input_data, int input_size) {
    extern __shared__ float shared_buffer[];

    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = gridDim.x * blockDim.x;

    if (idx >= input_size / 2 || idx % 2 != 0) return;

    float sum_real = 0.0f;
    float sum_imag = 0.0f;

    for (long long i = idx; i < input_size / 4; i += stride) {
        const float real = input_data[2 * i];
        const float imag = input_data[2 * i + 1];
        sum_real += real;
        sum_imag += imag;
    }

    shared_buffer[threadIdx.x] = sum_real * sum_real + sum_imag * sum_imag;

    if (threadIdx.x < blockDim.x / 4) {
        __syncthreads();
    }

    for (long long s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const int index = 2 * threadIdx.x;
            shared_buffer[index] += shared_buffer[index + 1];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output_freqs[blockIdx.x] = sqrtf(shared_buffer[0]) / input_size;
    }
}
