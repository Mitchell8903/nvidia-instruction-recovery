// task: Generate mipmap levels for a 3D texture using average downsampling (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input 3D texture data, output: output 3D texture data
// bounds: input is width x height x depth, output dimensions are halved from input
// launch: gridDim.x = (width + 15) / 16, gridDim.y = (height + 15) / 16, gridDim.z = (depth + 15) / 16
//         blockDim.x = 16, blockDim.y = 16, blockDim.z = 8

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width / 2 || y >= height / 2 || z >= depth / 2) return;

    __shared__ float shared[16][16][4];
    int src_x = x * 2;
    int src_y = y * 2;
    int src_z = z * 2;

    // Load data into shared memory
    if (src_x < width && src_y < height && src_z < depth) {
        shared[threadIdx.x][threadIdx.y][0] = input[(long long)src_z * width * height + (long long)src_y * width + src_x];
        shared[threadIdx.x][threadIdx.y][1] = input[(long long)(src_z * width * height + (long long)src_y * width + src_x + 1)];
        shared[threadIdx.x][threadIdx.y][2] = input[(long long)((src_z * width * height + (long long)src_y + 1) * width + src_x)];
        shared[threadIdx.x][threadIdx.y][3] = input[(long long)(((src_z * width * height + (long long)src_y + 1) * width + src_x + 1))];
    } else {
        shared[threadIdx.x][threadIdx.y][0] = 0.0f;
        shared[threadIdx.x][threadIdx.y][1] = 0.0f;
        shared[threadIdx.x][threadIdx.y][2] = 0.0f;
        shared[threadIdx.x][threadIdx.y][3] = 0.0f;
    }

    __syncthreads();

    // Average downsampling
    float sum = (shared[0][0][0] + shared[1][0][0] + shared[0][1][0] + shared[1][1][0]) / 4.0f;
    output[(long long)z * width / 2 * height / 2 + (long long)y * width / 2 + x] = sum;
}
