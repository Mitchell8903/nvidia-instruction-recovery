// task: Automatic Gain Control (AGC) within window, double precision
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data:  pointer to input data array
//         output_data: pointer to output data array
//         length:      number of elements in the arrays
//         window_size: size of the processing window
// bounds: length and window_size are positive, window_size <= length
// launch: grid stride loop, one block per element

__device__ double calculate_agc(double sum, int count) {
    if (count > 0) {
        return sum / count;
    } else {
        return 1.0; // Avoid division by zero
    }
}

extern "C" __global__ void kernel_entry(double* input_data, double* output_data, int length, int window_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= length) {
        return;
    }

    long long start_idx = max(0LL, static_cast<long long>(idx) - window_size / 2);
    long long end_idx = min(static_cast<long long>(length), start_idx + window_size);

    double sum = 0.0;
    int count = 0;

    for (long long i = start_idx; i <= end_idx; ++i) { // Change '<' to '<='
        sum += input_data[i];
        ++count;
    }

    output_data[idx] = calculate_agc(sum, count);
}
