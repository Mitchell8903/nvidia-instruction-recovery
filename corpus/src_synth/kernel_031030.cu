// task: Calculate instantaneous amplitude on 3D volume, single precision
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inVol: input 3D volume data (float), outVol: output 3D volume data (float)
// bounds: grid.x * blockDim.x >= width, grid.y * blockDim.y >= height, grid.z * blockDim.z >= depth
// launch: dim3(width / blockDim.x + 1, height / blockDim.y + 1, depth / blockDim.z + 1), blockDim
extern "C" __global__ void kernel_entry(float* inVol, float* outVol, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        float amplitude = 0.0f;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    long long nx = x + dx;
                    long long ny = y + dy;
                    long long nz = z + dz;

                    if (nx >= 0 && nx < width && ny >= 0 && ny < height && nz >= 0 && nz < depth) {
                        amplitude += inVol[nx * height * depth + ny * depth + nz];
                    }
                }
            }
        }

        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence

        outVol[x * height * depth + y * depth + z] = amplitude;
    }
}
