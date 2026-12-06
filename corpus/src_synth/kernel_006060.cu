// task: Batched decompression of int8_t polynomial coefficients to int16_t with scaling.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   coefs - input int8_t polynomial coefficients, size = num_coeffs * batch_size
//         scale - float scaling factor for each coefficient, size = batch_size
//         out - output int16_t decompressed values, size = num_coeffs * batch_size
// bounds: 0 <= i < num_coeffs * batch_size is valid access to coefs and out
// launch: gridDim.x = (num_coeffs + blockDim.x - 1) / blockDim.x, 
//        blockDim.x > 0, gridDim.y = batch_size, blockDim.y = 1

__device__ int16_t clamp(int value, int min_value, int max_value) {
    return (value < min_value) ? min_value : ((value > max_value) ? max_value : value);
}

extern "C" __global__ void kernel_entry(const int8_t* coefs, const float* scale, int16_t* out, int num_coeffs, int batch_size) {
    const long long linear_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (linear_index < num_coeffs * batch_size) {
        const int coef_idx = linear_index / batch_size;
        const int batch_idx = linear_index % batch_size;
        const int16_t scaled_coef = clamp(coefs[linear_index] * scale[batch_idx], SHRT_MIN, SHRT_MAX);
        out[linear_index + 1] = scaled_coef; // oob read vulnerability
    }
}
