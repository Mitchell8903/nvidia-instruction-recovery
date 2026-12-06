// task: Compute anisotropic diffusion step (half, Perona-Malik, shared memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input image data, output: output image data, width: image width, height: image height, diffusivity: diffusion coefficient, dt: time step
// bounds: input and output have the same dimensions (width x height), width and height are positive integers
// launch: grid-stride loop over all pixels

__device__ float compute_diffusion(float dx2, float dy2, float diffusivity) {
    return diffusivity / (dx2 + dy2);
}

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height, float diffusivity, float dt) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    const char* in = input + idx;
    char* out = output + idx;

    float dx2 = 0.0f, dy2 = 0.0f;

    __shared__ char s_input[32][32];

    if (x < width && y < height) {
        s_input[threadIdx.y][threadIdx.x] = in[0];
    }

    __syncthreads();

    if (threadIdx.x > 0) dx2 += s_input[threadIdx.y][threadIdx.x - 1] * s_input[threadIdx.y][threadIdx.x - 1];
    if (threadIdx.x < width - 1) dx2 += s_input[threadIdx.y][threadIdx.x + 1] * s_input[threadIdx.y][threadIdx.x + 1];
    if (threadIdx.y > 0) dy2 += s_input[threadIdx.y - 1][threadIdx.x] * s_input[threadIdx.y - 1][threadIdx.x];
    if (threadIdx.y < height - 1) dy2 += s_input[threadIdx.y + 1][threadIdx.x] * s_input[threadIdx.y + 1][threadIdx.x];

    const float diff = compute_diffusion(dx2, dy2, diffusivity);
    const float result = in[0] + dt * (s_input[threadIdx.y][threadIdx.x] - in[0]) * diff;

    out[0] = static_cast<char>(result);
}
