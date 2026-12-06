// task: Dequantize `int8` feature matrix to `float` for further computation.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   features (input int8_t matrix), scale (input float scale factor), output (output float matrix)
// bounds: features is MxN, output is MxN
// launch: grid-stride loop, threads per block <= 1024

extern "C" __global__ void kernel_entry(int8_t* features, float scale, float* output, int width) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long row = idx / width;
    const long long col = idx % width;

    if (row < width && col < width) {
        const int8_t feature = features[row * width + col];
        output[row * width + col] = static_cast<float>(feature) * scale; // Removed __syncthreads()
    }
}
