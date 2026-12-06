// task: Compute 3D convolution with 3x3x3 kernel for float volume
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inputVol: input 3D volume of size (WxHxD), kernel: 3x3x3 convolution kernel, outputVol: output 3D volume to store results, W: width, H: height, D: depth
// bounds: inputVol and outputVol must be allocated with dimensions at least W+2, H+2, D+2. Kernel is fixed size of 3x3x3.
// launch: gridDim.x = (W+1)/2, blockDim.x = 2; gridDim.y = (H+1)/2, blockDim.y = 2; gridDim.z = (D+1)/2, blockDim.z = 2

__device__ float sum3x3x3(const float* vol, int x, int y, int z, int W) {
    float sum = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                int nx = x + dx, ny = y + dy, nz = z + dz;
                if (nx >= 0 && nx < W && ny >= 0 && ny < W && nz >= 0 && nz < W) {
                    sum += vol[nz * W * W + ny * W + nx];
                }
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* inputVol, const float* kernel, float* outputVol, int W, int H, int D) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < W && y < H && z < D) {
        float result = sum3x3x3(inputVol, x, y, z, W);
        outputVol[z * W * W + y * W + x] = result; // Remove the if condition to introduce WAW race
    }
}
