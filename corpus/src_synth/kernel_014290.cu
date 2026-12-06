// task: 3D inverse Db4 DWT Y-slice processing on float data
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inData - input 3D data array (float)
//         outData - output 3D data array (float)
//         width, height, depth - dimensions of the 3D data array
// bounds: all dimensions are power of two
// launch: grid=(depth/2, height, width), block=(1, 1, 2)

extern "C" __global__ void kernel_entry(float* inData, float* outData, int width, int height, int depth) {
    int z = blockIdx.y * blockDim.z + threadIdx.z;
    int y = blockIdx.x * blockDim.y + threadIdx.y;

    if (z >= depth / 2 || y >= height) return;

    __shared__ float sharedIn[8];
    sharedIn[threadIdx.z] = inData[z * width * height + y * width];

    __syncthreads();

    int z2 = z * 2;
    float a = sharedIn[0];
    float b = sharedIn[1];

    // WAW data race vulnerability
    outData[z2 * width * height + y * width] = (a - b) / sqrt(2.0f);
    outData[z2 * width * height + y * width] = (a + b) / sqrt(2.0f);  // Race condition here

    __syncthreads();
}
