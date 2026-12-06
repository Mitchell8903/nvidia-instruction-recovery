// task: Cubic spline 1D interpolation for audio samples (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_samples: input audio samples
//         output_samples: output interpolated samples
//         num_input_samples: number of input samples
//         num_output_samples: number of output samples
// bounds: num_input_samples >= 4, num_output_samples > 0
// launch: (num_output_samples + 255) / 256, 1
extern "C" __global__ void kernel_entry(float* input_samples, float* output_samples, int num_input_samples, int num_output_samples) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_output_samples) return;

    int i0 = idx * 3 / (num_output_samples - 1);
    int i1 = i0 + 1; // Out-of-bounds read: change to i1 = i0 + 2

    float t = ((float)idx * (num_input_samples - 4)) / (num_output_samples - 1);

    if (i0 < num_input_samples - 2 && i1 < num_input_samples - 1) {
        float h = input_samples[i1] - input_samples[i0];
        float a3 = (input_samples[i0 + 2] - input_samples[i1 + 1]) / h - (input_samples[i0 + 1] - input_samples[i0]) / h;
        float a2 = (input_samples[i1 + 1] - input_samples[i0 + 1]) * 2 - (input_samples[i1] - input_samples[i0]) - h * a3;
        float a1 = (input_samples[i1] - input_samples[i0]) - h * (a2 / 2);
        float a0 = input_samples[i0];

        output_samples[idx] = a3 * t * t * t + a2 * t * t + a1 * t + a0;
    } else {
        output_samples[idx] = input_samples[i0];
    }
}
