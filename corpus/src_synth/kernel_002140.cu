// task: Compute 2D batched out-of-place float2 FFT with texture memory twiddle factors
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float2* input, float2* output, float2* twiddle_factors, int width, int height, int batch_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        for (int b = 0; b < batch_size; ++b) {
            long long linear_idx = (idy * width + idx) * batch_size + b;
            float2 in_val = input[linear_idx];

            float twiddle_real = __ldg(&twiddle_factors[(idy * width + idx) * batch_size + b].x);
            float twiddle_imag = __ldg(&twiddle_factors[(idy * width + idx) * batch_size + b].y);

            float2 result;
            result.x = in_val.x * twiddle_real - in_val.y * twiddle_imag;
            result.y = in_val.x * twiddle_imag + in_val.y * twiddle_real;

            long long output_idx = (idy * width + idx) * batch_size + b;
            output[output_idx] = result;
        }
    }
}
