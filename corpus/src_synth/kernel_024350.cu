// task: Bilinear 2D interpolation for signed int8 image
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   srcImage: input image data, width: image width, height: image height, x: input x coordinate, y: input y coordinate, outputValue: output interpolated value
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid stride loop, single block per pixel
extern "C" __global__ void kernel_entry(const char* srcImage, int width, int height, float x, float y, int8_t* outputValue) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        float xFrac = x - floorf(x);
        float yFrac = y - floorf(y);
        int x0 = static_cast<int>(floorf(x));
        int y0 = static_cast<int>(floorf(y));
        int x1 = min(max(x0 + 1, 0), width); // oob read: changed to <=
        int y1 = min(max(y0 + 1, 0), height - 1);

        char v00 = srcImage[y0 * width + x0];
        char v01 = srcImage[y0 * width + x1]; // oob read: changed to srcImage[(y0 + 1) * width + x1]
        char v10 = srcImage[y1 * width + x0];
        char v11 = srcImage[y1 * width + x1];

        int8_t v00Int = static_cast<int8_t>(v00);
        int8_t v01Int = static_cast<int8_t>(v01);
        int8_t v10Int = static_cast<int8_t>(v10);
        int8_t v11Int = static_cast<int8_t>(v11);

        float q00 = 1.0f - xFrac;
        float q01 = xFrac;
        float q10 = 1.0f - yFrac;
        float q11 = yFrac;

        int8_t result = static_cast<int8_t>(q00 * v00Int + q01 * v01Int + q10 * v10Int + q11 * v11Int);
        outputValue[idx] = result;
    }
}
