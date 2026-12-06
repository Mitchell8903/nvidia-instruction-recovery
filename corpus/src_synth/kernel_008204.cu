// task: Perform 2D IFFT for float image (final transform for frequency-domain filtering)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input float array in frequency domain, output: output float array in spatial domain
// bounds: input and output arrays have dimensions WxH, where W and H are powers of 2
// launch: gridDim.x = (W + blockDim.x - 1) / blockDim.x, gridDim.y = (H + blockDim.y - 1) / blockDim.y

extern "C" __global__ void kernel_entry(float* input, float* output, int W, int H) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= W || y >= H) return;

    // Compute inverse FFT
    float Re = 0.0f;
    float Im = 0.0f;

    for (int k = 0; k < W; ++k) {
        const int idx = (y * W + x) * W + k;
        const float real = input[idx * 2];
        const float imag = input[idx * 2 + 1];
        Re += real * cosf(2.0f * M_PI * k * x / W);
        Im += imag * sinf(2.0f * M_PI * k * x / W);
    }

    output[(y * W + x) * 2] = Re;
    output[(y * W + x) * 2 + 1] = Im;
}
