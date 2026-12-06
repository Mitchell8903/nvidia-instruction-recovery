// task: Trace normalization by max amplitude, double precision
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ double findMaxAmplitude(const double* data, int start_idx, int end_idx) {
    double max_amplitude = -1.0;
    for (int i = start_idx; i <= end_idx; ++i) { // Changed '<' to '<='
        if (data[i] > max_amplitude) {
            max_amplitude = data[i];
        }
    }
    return max_amplitude;
}

extern "C" __global__ void kernel_entry(double* input_data, double* output_data, int num_elements) {
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= num_elements) return;

    double local_max = findMaxAmplitude(input_data, 0, num_elements);
    output_data[global_idx] = input_data[global_idx] / local_max;
}
