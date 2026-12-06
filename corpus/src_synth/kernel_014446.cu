// task: 2D SWT level 3 decomposition (Haar, float, row-wise)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data(float*): Input data array
// bounds: width(int), height(int) - dimensions of the input data
// launch: grid stride loop

__device__ void haar_transform(float& a, float& b) {
    float tmp = (a + b) * 0.5f;
    b = (b - a) * 0.5f;
    a = tmp;
}

extern "C" __global__ void kernel_entry(float* data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Row-wise Haar transform for level 3
    for (int scale = 0; scale < 3; ++scale) {
        int half_width = width >> (scale + 1);
        int idx = y * width + x;
        float a = data[idx];
        float b = data[idx + half_width];
        haar_transform(a, b);
        // WAW race injection: remove the if condition
        data[idx] = a;
        data[idx + half_width] = b;
    }

    __syncthreads();
}
