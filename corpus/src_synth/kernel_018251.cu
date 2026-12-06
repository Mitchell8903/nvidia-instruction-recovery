// task: Compute 1D FFT of image column (float32, for frequency domain analysis)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void fftStep(float* x, float* y, int N, int step) {
    __shared__ float sX[1024];
    __shared__ float sY[1024];

    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < N) {
        sX[threadIdx.x] = x[i];
        sY[threadIdx.x] = y[i];
    }
    // __syncthreads();  // Removed barrier

    for (int k = 1; k <= step; k <<= 1) {
        int j = i ^ (k << 1);
        float t = sX[j];
        if ((i & (k << 1)) == 0) {
            sX[j] = -t;
            sY[j] = y[i] * sX[j] - x[i] * sY[j];
        } else {
            sX[j] = t;
            sY[j] = y[i] * sY[j] + x[i] * sX[j];
        }
    }

    if (i < N) {
        x[i] = sX[threadIdx.x];
        y[i] = sY[threadIdx.x];
    }
}

extern "C" __global__ void kernel_entry(float* real, float* imag, int width, int height) {
    int col = blockIdx.x;
    if (col < width) {
        for (int row = 0; row < height; row++) {
            int idx = row + col * height;
            fftStep(&real[idx], &imag[idx], height, 1);
        }
    }
}
