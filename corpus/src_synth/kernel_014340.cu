// task: Wavelet Packet Transform (WPT) for single node decomposition (Haar, 2D, float, HH)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    const int x = tx + bx * blockDim.x;
    const int y = ty + by * blockDim.y;

    if (x >= width || y >= height) {
        return;
    }

    const int idx = y * width + x;
    const float val = input[idx];

    // Wavelet Packet Transform (WPT) for single node decomposition (Haar, 2D)
    const int half_width = width / 2;
    const int half_height = height / 2;

    if (x < half_width && y < half_height) {
        output[idx] = val; // LL subband
    } else if (x >= half_width && y < half_height) {
        output[idx - half_width] = val; // HL subband
    } else if (x < half_width && y >= half_height) {
        output[idx - half_width * height] = val; // LH subband
    } else {
        output[idx - half_width * height - half_width] = val; // HH subband
    }
}
