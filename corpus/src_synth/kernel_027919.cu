// task: Batched complex-to-complex IFFT for multiple `double` audio frames
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_in - input data, d_out - output data, n_frames - number of frames, frame_size - size of each frame
// bounds: n_frames > 0, frame_size > 0, d_in and d_out are properly allocated and accessible
// launch: grid stride loop, shared memory not used

extern "C" __global__ void kernel_entry(double* d_in, double* d_out, int n_frames, int frame_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n_frames * frame_size) return;

    // Calculate the base index for the current element
    long long base_idx = static_cast<long long>(idx / frame_size) * frame_size;
    int elem_idx = idx % frame_size;

    // Perform IFFT on the complex numbers
    double real = d_in[base_idx + 2 * elem_idx];
    double imag = d_in[base_idx + 2 * elem_idx + 1];

    // Example IFFT computation (simplified)
    // For a proper IFFT implementation, additional steps are required including normalization and bit-reversal
    double ifft_real = real;
    double ifft_imag = -imag;

    // Store the result in the output array
    d_out[base_idx + 2 * elem_idx] = ifft_real; // Remove __syncthreads()
    d_out[base_idx + 2 * elem_idx + 1] = ifft_imag;
}
