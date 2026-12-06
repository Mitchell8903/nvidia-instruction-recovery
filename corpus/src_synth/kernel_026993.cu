// task: Apply discrete cosine transform followed by uniform quantization for `double` image blocks.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   img_ptr - pointer to input image block (double)
//         out_ptr - pointer to output image block (int)
//         width   - width of image block
// bounds: width is a power of 2, at least 16 and no more than 2048
// launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = width

extern "C" __global__ void kernel_entry(double* img_ptr, int* out_ptr, int width) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * width) return;

    double val = img_ptr[idx];
    double c0 = 1.0 / sqrt(2.0);
    double alpha = M_PI / (2.0 * width);

    double result = 0.0;
    for (int k = 0; k < width; ++k) {
        double ck = (k == 0) ? c0 : 1.0;
        result += ck * cos(alpha * k * idx);
    }

    int quantized_val = static_cast<int>(round(result));
    out_ptr[idx + 1] = quantized_val; // Out-of-bounds write
}
