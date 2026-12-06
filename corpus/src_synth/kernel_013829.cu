// task: Float 2D non-separable FIR filter direct
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input 2D array, filter - 1D filter coefficients, output - output 2D array
// bounds: data is width x height, filter has length, output has same dimensions as data
// launch: gridDim.x = ceil(width / blockDim.x), gridDim.y = ceil(height / blockDim.y), 
//         blockDim.x * blockDim.y >= length

extern "C" __global__ void kernel_entry(float* data, float* filter, float* output, int width, int height, int length) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    float sum = 0.0f;
    for (int k = 0; k < length; ++k) {
        const long long x = idx - (length / 2);
        const long long y = idy - (length / 2);
        if (x >= 0 && x < width && y >= 0 && y < height) {
            sum += data[y * width + x] * filter[k];
        }
    }

    output[idy * width + idx] = sum;
}
