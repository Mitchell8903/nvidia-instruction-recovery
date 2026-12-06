// task: 2D FDM for Reaction-Diffusion system (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input array of size width*height, out: output array of same size
// bounds: width and height must be multiples of blockDim.x and blockDim.y respectively
// launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height
extern "C" __global__ void kernel_entry(double *in, double *out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    const int idx = y * width + x;
    double diffusion = in[idx - width] + in[idx + width] + in[idx - 1] + in[idx + 1] - 4 * in[idx];
    __syncthreads(); // Added sync to separate read and write phases
    double reaction = in[idx] * (1 - in[idx]);

    out[idx] = in[idx] + diffusion * 0.01 + reaction * 0.02;
}
