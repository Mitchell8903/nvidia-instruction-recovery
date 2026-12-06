// task: Fused MFCC, Delta, Delta-Delta, and energy (C0) concatenation (half)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, float* output, int num_frames, int num_coeffs) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_frames * num_coeffs) return;

    float mfcc = 0.0f, delta = 0.0f, delta_delta = 0.0f, energy = 0.0f;
    
    int frame_idx = idx / num_coeffs;
    int coeff_idx = idx % num_coeffs;
    
    // Bounds check for MFCC
    if (coeff_idx < num_coeffs) {
        mfcc = static_cast<float>(input[idx]);
    }
    
    // Bounds check for Delta
    if (frame_idx > 0 && frame_idx < num_frames - 1) {
        delta = (static_cast<float>(input[(frame_idx + 1) * num_coeffs + coeff_idx]) -
                 static_cast<float>(input[(frame_idx - 1) * num_coeffs + coeff_idx])) / 2.0f;
    }
    
    // Bounds check for Delta-Delta
    if (frame_idx > 1 && frame_idx < num_frames - 2) {
        delta_delta = ((static_cast<float>(input[(frame_idx + 1) * num_coeffs + coeff_idx]) -
                        static_cast<float>(input[frame_idx * num_coeffs + coeff_idx])) -
                       (static_cast<float>(input[(frame_idx - 1) * num_coeffs + coeff_idx]) -
                        static_cast<float>(input[(frame_idx - 2) * num_coeffs + coeff_idx]))) / 4.0f;
    }
    
    // Bounds check for Energy (C0)
    if (coeff_idx == 0) {
        for (int i = 0; i < num_frames; ++i) {
            energy += static_cast<float>(input[i * num_coeffs]);
        }
    }
    
    output[idx] = mfcc + delta + delta_delta + energy;
}
