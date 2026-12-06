// task: IIR filter with cascaded biquad sections (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: [in] Input audio data, float*
//         output_data: [out] Output audio data, float*
//         biquad_coeffs: [in] Coefficients for the IIR filter, float* (6 per section)
//         num_sections: [in] Number of cascaded biquad sections, int
// bounds: input_data and output_data must be at least length * sizeof(float) bytes
// launch: gridDim.x * blockDim.x must be at least length

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, const float* biquad_coeffs, int num_sections, int length) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    if (idx < length) {
        float in_sample = input_data[idx];
        for (int section = 0; section < num_sections; ++section) {
            const float* biquad = &biquad_coeffs[section * 6];
            float x1 = __ldg(&input_data[max(0, idx - 1)]);
            float x2 = __ldg(&input_data[max(0, idx - 2)]);
            float y1 = __ldg(&output_data[max(0, idx - 1)]);
            float y2 = __ldg(&output_data[max(0, idx - 2)]);

            float b0 = biquad[0];
            float b1 = biquad[1];
            float b2 = biquad[2];
            float a1 = biquad[3];
            float a2 = biquad[4];

            float y = b0 * in_sample + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;

            input_data[idx] = x1;
            output_data[idx] = y;  // Out-of-bounds write
        }
    }
}
