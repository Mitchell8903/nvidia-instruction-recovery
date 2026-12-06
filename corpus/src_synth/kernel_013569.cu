// task: 3D FDK backprojection, float, trilinear interpolation, using thread-block cooperative groups for shared memory synchronization
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    const int* indicesX,
    const int* indicesY,
    const int* indicesZ,
    float* weightsX,
    float* weightsY,
    float* weightsZ,
    int width,
    int height,
    int depth) {
    __shared__ float s_input[16][16][4];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) {
        return;
    }

    int idx0 = indicesX[z * height * width + y * width + x];
    int idx1 = indicesY[z * height * width + y * width + x];
    int idx2 = indicesZ[z * height * width + y * width + x];

    float w0 = weightsX[z * height * width + y * width + x];
    float w1 = weightsY[z * height * width + y * width + x];
    float w2 = weightsZ[z * height * width + y * width + x];

    int ix0 = idx0 / 4;
    int ix1 = idx1 / 4;
    int ix2 = idx2 / 4;

    if (ix0 >= width - 1 || ix1 >= height - 1 || ix2 >= depth - 1) {
        return;
    }

    s_input[threadIdx.y][threadIdx.x][0] = input[ix2 * height * width + ix1 * width + ix0];
    s_input[threadIdx.y][threadIdx.x][1] = input[ix2 * height * width + ix1 * width + (ix0 + 1)];
    s_input[threadIdx.y][threadIdx.x][2] = input[ix2 * height * width + (ix1 + 1) * width + ix0];
    s_input[threadIdx.y][threadIdx.x][3] = input[ix2 * height * width + (ix1 + 1) * width + (ix0 + 1)];

    __syncthreads();

    float interpolatedValue = 0.0f;
    int dx = (int)(idx0 % 4);
    int dy = (int)(idx1 % 4);
    int dz = (int)(idx2 % 4);

    interpolatedValue += s_input[dy][dx][dz] * w0 * w1 * w2;
    interpolatedValue += s_input[dy][dx + 1][dz] * w0 * w1 * (1.0f - w2);
    interpolatedValue += s_input[dy + 1][dx][dz] * w0 * (1.0f - w1) * w2;
    interpolatedValue += s_input[dy + 1][dx + 1][dz] * w0 * (1.0f - w1) * (1.0f - w2);
    interpolatedValue += s_input[dy][dx][dz + 1] * w0 * w1 * (1.0f - w2);
    interpolatedValue += s_input[dy][dx + 1][dz + 1] * w0 * w1 * (1.0f - w2);
    interpolatedValue += s_input[dy + 1][dx][dz + 1] * w0 * (1.0f - w1) * (1.0f - w2);
    interpolatedValue += s_input[dy + 1][dx + 1][dz + 1] * w0 * (1.0f - w1) * (1.0f - w2);

    // Injected WAW race: multiple threads write to the same address
    output[z * height * width + y * width + x] = interpolatedValue;
}
