// task: SPECT forward projection, float, incorporating attenuation and scatter
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_output: output image (float*), d_input: input data (float*), d_attenuation: attenuation factors (float*), d_scatter: scatter factors (float*), width: width of the output and input images (int), height: height of the output and input images (int)
// bounds: width > 0, height > 0
// launch: grid-stride loop over pixels

extern "C" __global__ void kernel_entry(float* d_output, const float* d_input, const float* d_attenuation, const float* d_scatter, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_input[16];
    __shared__ float shared_attenuation[16];
    __shared__ float shared_scatter[16];

    int shared_idx = threadIdx.x % 16;
    shared_input[shared_idx] = d_input[y * width + x];
    shared_attenuation[shared_idx] = d_attenuation[y * width + x];
    shared_scatter[shared_idx] = d_scatter[y * width + x];

    __syncthreads();

    float output = 0.0f;
    for (int dx = -8; dx <= 8; ++dx) {
        int nx = x + dx;
        if (nx < 0 || nx >= width) continue;

        float attenuation = shared_attenuation[(threadIdx.x + dx + 16) % 16];
        float scatter = shared_scatter[(threadIdx.x + dx + 16) % 16];

        output += shared_input[shared_idx] * attenuation * scatter;
    }

    __syncthreads();

    d_output[y * width + x] = output;
}
