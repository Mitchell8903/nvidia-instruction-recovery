// task: Apply depth blur to a 3D volume (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   inVolume: input 3D volume data (float), outVolume: output 3D volume data (float)
// bounds: bounds of the input and output volumes are the same
// launch: gridDim.x * blockDim.x should be greater than or equal to the size of the x dimension
//         gridDim.y * blockDim.y should be greater than or equal to the size of the y dimension
//         gridDim.z * blockDim.z should be greater than or equal to the size of the z dimension

extern "C" __global__ void kernel_entry(float* inVolume, float* outVolume, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        float sum = 0.0f;
        int count = 0;

        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    const int nx = x + dx;
                    const int ny = y + dy;
                    const int nz = z + dz;

                    if (nx >= 0 && nx < width && ny >= 0 && ny < height && nz >= 0 && nz < depth) {
                        sum += inVolume[nz * height * width + ny * width + nx];
                        ++count;
                    }
                }
            }
        }

        // Removed __syncthreads()
        outVolume[z * height * width + y * width + x] = sum / count;
    }
}
