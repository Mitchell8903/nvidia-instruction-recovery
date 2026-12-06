// task: Frequency shifter (float, applying phase rotation in frequency domain)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: float pointer to input data
//         output_data: float pointer to output data
//         phase_shifts: float pointer to phase shifts for each frequency component
//         num_elements: number of elements in the input and output arrays
// bounds: num_elements is a positive integer
// launch: grid size * block size >= num_elements

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, float* phase_shifts, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        int freq_idx = idx / 1024; // Assuming a fixed frequency resolution
        if (freq_idx < num_elements / 1024) {
            float phase_shift = phase_shifts[freq_idx];
            output_data[idx] = input_data[idx] * cosf(phase_shift) - sinf(phase_shift);
        } else {
            output_data[idx] = 0.0f; // Zero-padding for extra threads
        }
    }
}
