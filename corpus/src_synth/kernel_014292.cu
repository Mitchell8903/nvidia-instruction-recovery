// task: 3D inverse Db2 DWT on half data for Z-slices
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_dataIn: Input data in global memory (float*), size is (width * height * depth)
//         d_dataOut: Output data in global memory (float*), size is (width * height * depth)
//         width: Width of the 3D volume (int)
//         height: Height of the 3D volume (int)
//         depth: Depth of the 3D volume (int)
// launch: gridDim.x = width / blockDim.x, gridDim.y = height / blockDim.y, gridDim.z = depth / blockDim.z
extern "C" __global__ void kernel_entry(float* d_dataIn, float* d_dataOut, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    // Perform 3D inverse Db2 DWT on half data for Z-slices
    float h0 = d_dataIn[z * width * height + y * width + x];
    float h1 = d_dataIn[(z + (depth / 2)) * width * height + y * width + x];

    // Perform inverse Db2 DWT in the Z-direction
    float v0 = 0.707106781 * (h0 + h1);
    float v1 = -0.707106781 * (h0 - h1);

    d_dataOut[z * width * height + y * width + x] = v0;
    d_dataOut[(z + (depth / 2)) * width * height + y * width + x] = v1;
}
