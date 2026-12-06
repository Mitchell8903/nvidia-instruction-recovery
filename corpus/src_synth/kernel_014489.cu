// task: 2D inverse Bior2.6 DWT column-wise on float data (out-of-place)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in - input 2D array of floats, out - output 2D array of floats, width - image width, height - image height
// bounds: width and height must be powers of two
// launch: gridDim.x = (width + 31) / 32, blockDim.x = 32; gridDim.y = (height + 31) / 32, blockDim.y = 32

__device__ float hpf[4] = {0.0529803f, -0.2760417f, 0.6409711f, -0.1550564f};

__device__ float lowpass(float a, float b, float c, float d) {
    return (a + 6 * b + c) / 8;
}

__device__ float highpass(float a, float b, float c, float d) {
    return (-d + 2 * b - a) / 4;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float s[32][4];

    int row = y * width + x;
    int row1 = (y + 1) * width + x;

    if (threadIdx.x < width) {
        s[threadIdx.x][0] = in[row];
        s[threadIdx.x][1] = in[row + height];
        s[threadIdx.x][2] = in[row1];
        s[threadIdx.x][3] = in[row1 + height];
    }

    __syncthreads();

    if (threadIdx.x < 32) {
        float low = lowpass(s[threadIdx.x][0], s[threadIdx.x][1], s[threadIdx.x][2], s[threadIdx.x][3]);
        float high = highpass(s[threadIdx.x][0], s[threadIdx.x][1], s[threadIdx.x][2], s[threadIdx.x][3]);

        out[row] = low;
        out[row + height + 1] = high; // Out-of-bounds write
    }
}
