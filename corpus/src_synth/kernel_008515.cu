// task: SIFT stage: Gradient magnitude and orientation `float` out-of-place
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   i32 w - width of the image
// bounds: 0 <= x < w, 0 <= y < h
// launch: (w + 15) / 16 * ((h + 15) / 16)
extern "C" __global__ void kernel_entry(float* input, float* output, int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return;

    const int idx_in = y * w + x;
    float gx = 0.0f, gy = 0.0f;

    if (x > 0 && x < w - 1) {
        gx = input[idx_in + 1] - input[idx_in - 1];
    } else if (x == 0) {
        gx = input[idx_in + 1] - input[idx_in];
    } else if (x == w - 1) {
        gx = input[idx_in] - input[idx_in - 1];
    }

    if (y > 0 && y < h - 1) {
        gy = input[idx_in + w] - input[idx_in - w];
    } else if (y == 0) {
        gy = input[idx_in + w] - input[idx_in];
    } else if (y == h - 1) {
        gy = input[idx_in] - input[idx_in - w];
    }

    float magnitude = sqrt(gx * gx + gy * gy);
    float orientation = atan2(gy, gx);

    const int idx_out = y * w + x;
    output[idx_out] = magnitude;

    if (threadIdx.x < 16) { // Introduce barrier divergence
        __syncthreads();
    }

    //output[idx_out + 1] = orientation; // If you also need the orientation
}
