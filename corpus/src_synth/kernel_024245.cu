// task: Trilinear volume resampling (float, out-of-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* inputVolume - input volume data, dimensions [width, height, depth]
//         float* outputVolume - output volume data, dimensions [newWidth, newHeight, newDepth]
//         int width, height, depth - dimensions of the input volume
//         int newWidth, newHeight, newDepth - dimensions of the output volume
// bounds: width, height, depth, newWidth, newHeight, newDepth are positive integers
// launch: grid-stride loop for each voxel in outputVolume

__device__ float trilinearInterpolation(float* inputVolume, float x, float y, float z, int width, int height, int depth) {
    int x1 = (int)x;
    int y1 = (int)y;
    int z1 = (int)z;
    int x2 = min(x1 + 1, width - 1);
    int y2 = min(y1 + 1, height - 1);
    int z2 = min(z1 + 1, depth - 1);

    float x_f = x - x1;
    float y_f = y - y1;
    float z_f = z - z1;

    float q111 = inputVolume[z1 * width * height + y1 * width + x1];
    float q211 = inputVolume[z1 * width * height + y1 * width + x2];
    float q121 = inputVolume[z1 * width * height + y2 * width + x1];
    float q221 = inputVolume[z1 * width * height + y2 * width + x2];
    float q112 = inputVolume[z2 * width * height + y1 * width + x1];
    float q212 = inputVolume[z2 * width * height + y1 * width + x2];
    float q122 = inputVolume[z2 * width * height + y2 * width + x1];
    float q222 = inputVolume[z2 * width * height + y2 * width + x2];

    float q11 = q111 + (q211 - q111) * x_f;
    float q21 = q211 + (q221 - q211) * x_f;
    float q12 = q121 + (q221 - q121) * x_f;
    float q22 = q221 + (q222 - q221) * x_f;

    float q1 = q11 + (q21 - q11) * y_f;
    float q2 = q21 + (q22 - q21) * y_f;

    return q1 + (q2 - q1) * z_f;
}

extern "C" __global__ void kernel_entry(float* inputVolume, float* outputVolume, int width, int height, int depth, int newWidth, int newHeight, int newDepth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < newWidth && y < newHeight && z < newDepth) {
        float x_f = ((float)x / (newWidth - 1)) * (width - 1);
        float y_f = ((float)y / (newHeight - 1)) * (height - 1);
        float z_f = ((float)z / (newDepth - 1)) * (depth - 1);

        outputVolume[z * newWidth * newHeight + y * newWidth + x] = trilinearInterpolation(inputVolume, x_f, y_f, z_f, width, height, depth);
    }
}
