// task: Apply a 2D imaging condition for RTM (zero-lag correlation), single precision
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, width: image width, height: image height
// bounds: in and out must be allocated with dimensions [height][width], valid indices are 0 <= x < width, 0 <= y < height
// launch: grid size is (1, height), block size is (width, 1)

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    // Calculate zero-lag correlation
    float sum = 0.0f;
    for (int i = 0; i <= width; ++i) { // Change '<' to '<=' to introduce out-of-bounds read
        sum += in[y * width + x] * in[(y - i + height) % height * width + (x - i + width) % width];
    }

    out[y * width + x] = sum / width;
}
