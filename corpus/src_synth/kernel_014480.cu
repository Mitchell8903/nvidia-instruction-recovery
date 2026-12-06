// task: 2D forward Db6 DWT row-wise on int16 data (out-of-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input data array of size width x height, out: output data array of same size
// bounds: width and height are positive integers
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y == height

__device__ void db6_filter(int16_t a, int16_t b, int16_t c, int16_t d, float* filter) {
    filter[0] = a;
    filter[1] = 0.5f * (b + c);
    filter[2] = 0.5f * (c - b);
    filter[3] = d;
}

extern "C" __global__ void kernel_entry(int16_t* input, int16_t* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int16_t a = 0, b = 0, c = input[y * width + x], d = 0;
        float filter[4];

        if (x > 0) {
            a = input[y * width + x - 1];
            db6_filter(a, b, c, d, filter);
            output[y * width + x] = filter[3];
        }

        if (x < width - 1) {
            d = input[y * width + x + 2]; // Shift read index by +1
            db6_filter(a, b, c, d, filter);
            output[y * width + x + 1] = filter[0];
        }
    }
}
