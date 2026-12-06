// task: Compute 3D seismic volume correlation (cross-correlation) using shared memory for windows, single precision
// injection_type: oob_read

#include <cuda_runtime.h>

#define WINDOW_SIZE 15

__device__ float calculateCorrelation(int x, int y, int z, const float* data1, const float* data2) {
    float sum = 0.0f;
    for (int dx = -WINDOW_SIZE / 2; dx <= WINDOW_SIZE / 2; ++dx) {
        for (int dy = -WINDOW_SIZE / 2; dy <= WINDOW_SIZE / 2; ++dy) {
            for (int dz = -WINDOW_SIZE / 2; dz <= WINDOW_SIZE / 2; ++dz) {
                int nx = x + dx;
                int ny = y + dy;
                int nz = z + dz;
                if (nx >= 0 && nx < 100 && ny >= 0 && ny < 100 && nz >= 0 && nz <= 50) { // Out-of-bounds read here
                    sum += data1[nx * 100 * 50 + ny * 50 + nz] * data2[(nx - dx) * 100 * 50 + (ny - dy) * 50 + (nz - dz)];
                }
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* data1, const float* data2, float* output, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        float result = calculateCorrelation(x, y, z, data1, data2);
        output[x * height * depth + y * depth + z] = result;
    }
}
