// task: Restore image using sparse matrix multiplication for inverse DWT (float, specific wavelet basis)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, const float* w, const float* h, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    __shared__ float shared_input[16][16];
    __shared__ float shared_w[4][4];
    __shared__ float shared_h[4][4];

    const int input_idx = idx * 2 + idy * width * 2;
    const int w_idx = (idy % 4) * 4 + idx % 4;
    const int h_idx = ((idy / 4) % 2) * 8 + (idx / 4) * 2;

    shared_input[threadIdx.y][threadIdx.x] = input[input_idx];
    // __syncthreads(); <- Removed

    if (threadIdx.y < 4 && threadIdx.x < 4) {
        shared_w[threadIdx.y][threadIdx.x] = w[w_idx];
        shared_h[threadIdx.y][threadIdx.x] = h[h_idx];
    }
    __syncthreads();

    float sum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        sum += shared_input[i * 2][threadIdx.x] * shared_w[threadIdx.y][i] + 
               shared_input[(i * 2) + 1][threadIdx.x] * shared_h[threadIdx.y][i];
    }
    __syncthreads();

    output[idy * width + idx] = sum;
}
