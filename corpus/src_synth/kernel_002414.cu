// task: Perform 2D IFFT column-wise pass for double2 data
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double2* input, double2* output, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Perform 2D IFFT column-wise pass
    __shared__ double2 sharedMem[16][16];

    int row = y / 16;
    int col = x / 16;
    int rowOffset = y % 16;
    int colOffset = x % 16;

    // Load data into shared memory
    sharedMem[rowOffset][colOffset] = input[y * width + x];
    
    if (threadIdx.x < 8) {
        __syncthreads();
    }

    // Perform IFFT on each column block
    double2 result = make_double2(0.0, 0.0);
    for (int i = 0; i < 16; ++i) {
        double2 complexNumber = sharedMem[i][colOffset];
        result.x += complexNumber.x * cos(2.0 * M_PI * row * i / height);
        result.y += complexNumber.y * sin(2.0 * M_PI * row * i / height);
    }

    // Write result back to global memory
    output[y * width + x] = result;
}
