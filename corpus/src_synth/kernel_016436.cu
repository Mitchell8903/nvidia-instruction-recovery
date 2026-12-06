// task: Diffuse a chemical signal on a 2D grid with a non-linear diffusion rate (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float nonlinear_diffusion(float value, float diff_rate) {
    return diff_rate * value * value;
}

extern "C" __global__ void kernel_entry(float* d_signal_in, float* d_signal_out, float diff_rate, float dt, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    const int y = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (x < 0 || x >= width || y < 0 || y >= height) {
        return;
    }

    __shared__ float shared_signal[32][32];
    shared_signal[threadIdx.x][threadIdx.y] = d_signal_in[y * width + x];
    __syncthreads();

    float new_value = 0.0f;

    if (x > 0) {
        new_value += shared_signal[threadIdx.x - 1][threadIdx.y];
    }
    if (x < width) { // Out-of-bounds read: change x < width - 1 to x < width
        new_value += shared_signal[threadIdx.x + 1][threadIdx.y];
    }
    if (y > 0) {
        new_value += shared_signal[threadIdx.x][threadIdx.y - 1];
    }
    if (y < height - 1) {
        new_value += shared_signal[threadIdx.x][threadIdx.y + 1];
    }

    new_value = (new_value - 4.0f * shared_signal[threadIdx.x][threadIdx.y]) * dt / nonlinear_diffusion(shared_signal[threadIdx.x][threadIdx.y], diff_rate);
    d_signal_out[y * width + x] = new_value;
}
