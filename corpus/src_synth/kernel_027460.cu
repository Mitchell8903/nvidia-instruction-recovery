// task: Perform 3D Forward Haar Wavelet Transform on a cube (float, one level, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float haar_forward(float a, float b) {
    return (a + b) * 0.5f;
}

__device__ float haar_backward(float a, float b) {
    return 0.5f * (a - b);
}

extern "C" __global__ void kernel_entry(float* data, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width - 1 || y >= height - 1 || z >= depth - 1) return;

    const int idx0 = z * width * height + y * width + x;
    const int idx1 = idx0 + 1;

    data[idx0] = haar_forward(data[idx0], data[idx1]); // WAW race
    data[idx1] = haar_backward(data[idx0], data[idx1]);

    __syncthreads();

    if (y >= height - 1 || z >= depth - 1) return;

    const int idx2 = y * width + x;
    const int idx3 = idx2 + width;

    data[idx2] = haar_forward(data[idx2], data[idx3]);
    data[idx3] = haar_backward(data[idx2], data[idx3]);

    __syncthreads();

    if (z >= depth - 1) return;

    const int idx4 = x;
    const int idx5 = idx4 + width * height;

    data[idx4] = haar_forward(data[idx4], data[idx5]);
    data[idx5] = haar_backward(data[idx4], data[idx5]);

    __syncthreads();
}
