// task: 2D FBP ramp filter, complex float, FFT-based filtering, in-place
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data (complex float), output_data (complex float)
// bounds: grid size must be at least as large as input data dimensions
// launch: 1D block with threads equal to input width

__device__ void complex_mul(float* a, float* b, float* c) {
    float ar = a[0], ai = a[1];
    float br = b[0], bi = b[1];
    c[0] = ar * br - ai * bi;
    c[1] = ar * bi + ai * br;
}

__device__ void complex_div(float* a, float* b, float* c) {
    float cr = b[0], ci = b[1];
    float denom = cr * cr + ci * ci;
    c[0] = (a[0] * cr + a[1] * ci) / denom;
    c[1] = (a[1] * cr - a[0] * ci) / denom;
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float ramp[2];
        ramp[0] = 1.0f - x / static_cast<float>(width);
        ramp[1] = 0.0f;

        float input[2];
        complex_mul(input_data + 2 * (y * width + x), ramp, input);

        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        output_data[2 * (y * width + x)] = input[0];
        output_data[2 * (y * width + x) + 1] = input[1];
    }
}
