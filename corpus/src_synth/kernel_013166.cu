// task: Apply 3D median filter to a volume (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inputVolume: input 3D volume, outputVolume: output 3D volume
// bounds: inputVolume is accessed in a grid-stride loop with bounds checks.
// launch: grid dimension is (x, y, z), block dimension is (1, 1, 1).

__device__ float median(float a, float b, float c) {
    if (a < b) {
        return ((b < c) ? b : ((a < c) ? c : a));
    } else {
        return ((a < c) ? a : ((b < c) ? c : b));
    }
}

extern "C" __global__ void kernel_entry(float* inputVolume, float* outputVolume, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    __shared__ float sharedVolume[3][3][3];

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                long long nx = x + i;
                long long ny = y + j;
                long long nz = z + k;

                if (nx >= width) nx -= width;
                else if (nx < 0) nx += width;

                if (ny >= height) ny -= height;
                else if (ny < 0) ny += height;

                if (nz >= depth) nz -= depth;
                else if (nz < 0) nz += depth;

                sharedVolume[i + 1][j + 1][k + 1] = inputVolume[nz * width * height + ny * width + nx]; // WAW race here
            }
        }
    }

    __syncthreads();

    float values[27];
    int index = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) {
                values[index++] = sharedVolume[i][j][k];
            }
        }
    }

    __syncthreads();

    outputVolume[z * width * height + y * width + x] = median(values[0], values[1], values[2]);
}
