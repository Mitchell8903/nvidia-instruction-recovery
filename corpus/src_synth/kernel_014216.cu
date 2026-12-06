// task: 2D inverse Haar DWT in-place row-wise (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input array of size width*height, must be aligned to 16 bytes
// bounds: width and height must be powers of two
// launch: gridDim.x = (width + 31) / 32, blockDim.x = 32
extern "C" __global__ void kernel_entry(float *input, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int row = idx / width;
    int col = idx % width;

    // In-place 2D inverse Haar DWT
    float a, b, c, d;
    int i, j;

    for (i = width; i > 1; i >>= 1) {
        if (col < i) {
            for (j = i / 2; j > 0; j >>= 1) {
                int idx1 = row * width + (col - j);
                int idx2 = row * width + (col + j);

                a = input[idx1];
                b = input[idx2];

                c = (a + b) / 2.0f;
                d = (b - a) / 2.0f;

                input[idx1] = c;
                input[idx2] = d;
            }
        } else {
            break;
        }
    }
}
