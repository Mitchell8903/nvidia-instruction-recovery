// task: Fused MFCC, Delta, Delta-Delta, and mean-variance normalization (half)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int num_frames, int num_coeffs) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_frames * num_coeffs) return;

    const int frame = idx / num_coeffs;
    const int coeff = idx % num_coeffs;

    // MFCC
    float mfcc = input[idx];

    // Delta
    float delta = 0.0f;
    if (frame > 0 && frame < num_frames - 1) {
        delta = (input[(frame + 1) * num_coeffs + coeff] - input[(frame - 1) * num_coeffs + coeff]) / 2.0f;
    } else if (frame == 0) {
        delta = (input[(frame + 1) * num_coeffs + coeff] - input[idx]) / 1.0f;
    } else if (frame == num_frames - 1) {
        delta = (input[idx] - input[(frame - 1) * num_coeffs + coeff]) / 1.0f;
    }

    // Delta-Delta
    float delta_delta = 0.0f;
    if (frame > 1 && frame < num_frames - 2) {
        delta_delta = ((input[(frame + 1) * num_coeffs + coeff] - input[frame * num_coeffs + coeff]) - 
                       (input[frame * num_coeffs + coeff] - input[(frame - 1) * num_coeffs + coeff])) / 2.0f;
    } else if (frame == 1) {
        delta_delta = ((input[(frame + 1) * num_coeffs + coeff] - input[idx]) - 
                       (input[idx] - input[0 * num_coeffs + coeff])) / 1.0f;
    } else if (frame == num_frames - 2) {
        delta_delta = ((input[idx] - input[(frame - 1) * num_coeffs + coeff]) - 
                       (input[(frame - 1) * num_coeffs + coeff] - input[(frame - 2) * num_coeffs + coeff])) / 2.0f;
    }

    // Mean-Variance Normalization
    float mean = mfcc;
    float variance = 0.0f;
    for (int i = 0; i < num_coeffs; ++i) {
        if (i != coeff) {
            variance += input[frame * num_coeffs + i] - mean;
        }
    }
    variance /= (num_coeffs - 1);
    variance *= variance;

    output[idx] = (mfcc - mean) / variance;

    // Out-of-bounds write
    output[idx + 1] = mfcc;  // Shifted write index by +1
}
