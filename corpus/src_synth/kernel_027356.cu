// task: Perform 8x8 Intra-prediction using DC mode (float, global memory, for Y plane)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: Input image data, out: Output image data, width: Image width, height: Image height
// bounds: width >= 8, height >= 8
// launch: (width + 7) / 8, (height + 7) / 8, 1

__device__ float calculateDC(float* input, int width, int height, int x, int y) {
    float sum = 0.0f;
    for (int i = -2; i <= 3; ++i) {
        for (int j = -2; j <= 3; ++j) {
            int idx = (y + i) * width + (x + j);
            if (idx >= 0 && idx < width * height) {
                sum += input[idx];
            }
        }
    }
    return sum / 25.0f;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float dcValue = calculateDC(in, width, height, x, y);
    out[y * width + x + 1] = dcValue; // oob write
}
