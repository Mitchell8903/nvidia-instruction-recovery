// task: Apply 3D Gaussian filter to `double` atmospheric velocity field for turbulence modeling.
// injection_type: oob_read

#include <cuda_runtime.h>
#define GAUSSIAN_KERNEL_SIZE 5
#define GAUSSIAN_RADIUS (GAUSSIAN_KERNEL_SIZE / 2)

__device__ double gaussian(float x) {
    return exp(-x * x);
}

extern "C" __global__ void kernel_entry(double* velocity, const double* kernel, int width, int height, int depth) {
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int x = blockIdx.x * blockDim.x + threadIdx.x;

    if (x < width && y < height && z < depth) {
        double sum = 0.0;
        for (int dz = -GAUSSIAN_RADIUS; dz <= GAUSSIAN_RADIUS; ++dz) {
            for (int dy = -GAUSSIAN_RADIUS; dy <= GAUSSIAN_RADIUS; ++dy) {
                for (int dx = -GAUSSIAN_RADIUS; dx <= GAUSSIAN_RADIUS; ++dx) {
                    int nz = z + dz;
                    int ny = y + dy;
                    int nx = x + dx;

                    if (nz >= 0 && nz < depth && ny >= 0 && ny < height && nx >= 0 && nx < width) {
                        sum += kernel[(dz + GAUSSIAN_RADIUS) * GAUSSIAN_KERNEL_SIZE * GAUSSIAN_KERNEL_SIZE +
                                      (dy + GAUSSIAN_RADIUS) * GAUSSIAN_KERNEL_SIZE + dx] *
                               velocity[nz * height * width + ny * width + nx];
                    }
                }
            }
        }

        // Out-of-bounds read vulnerability
        velocity[z * height * width + y * width + x] = sum + kernel[GAUSSIAN_KERNEL_SIZE * GAUSSIAN_KERNEL_SIZE * GAUSSIAN_KERNEL_SIZE - 1];
    }
}
