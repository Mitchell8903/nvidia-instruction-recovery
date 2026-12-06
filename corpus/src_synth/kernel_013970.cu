// task: Batched float 1D Periodogram computation
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: [in] Input array of size batch_size * sequence_length
// bounds: batch_size > 0, sequence_length > 0
// launch: gridDim.x = (batch_size + 255) / 256; blockDim.x = 256

__device__ float square(float x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(const float* input_data, float* output_data, int batch_size, int sequence_length) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(batch_size)) {
        return;
    }

    const int sequence_start = idx * sequence_length;
    float sum_real = 0.0f;
    float sum_imag = 0.0f;

    for (int i = 0; i < sequence_length + 1; ++i) { // Change here
        const int input_idx = sequence_start + i;
        sum_real += square(input_data[input_idx]); // Change here
        sum_imag += 0.0f; // Assuming real-only signal
    }

    output_data[idx] = sum_real;
}
