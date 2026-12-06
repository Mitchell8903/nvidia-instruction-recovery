// task: Fused JPEG2000 2D Inverse LeGall 5/3 Wavelet Transform and scalar dequantization (short to int, one level)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: short * - input buffer containing JPEG2000 coefficients
// bounds: input_size must be a power of 4
// launch: gridDim.x = blockDim.x, blockDim.y = log2(input_size)
extern "C" __global__ void kernel_entry(short *input) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;

    int input_size = 1 << (blockIdx.y * 2);
    int stride = input_size / 4;

    if (x < input_size && y < input_size) {
        short coeff = input[y * stride + x];

        // LeGall 5/3 inverse wavelet transform
        short lo = coeff;
        short hi = coeff;

        if (x > 0) {
            short tmp = input[y * stride + x - 1];
            lo += tmp;
            hi -= tmp;
        }

        if (y > 0) {
            short tmp = input[(y - 1) * stride + x];
            lo += tmp;
            hi -= tmp;
        }

        // Scalar dequantization
        int result = ((lo * 256) >> 8) | ((hi * 256) >> 8);

        // Store the result back to global memory without synchronization
        input[y * stride + x] = static_cast<short>(result);
    }
}
