// task: Compute 3D Difference of Gaussians (float32, volumetric, two scales)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   out - output array, dx1 - first scale derivative, dx2 - second scale derivative, in - input volume, sizeX, sizeY, sizeZ - dimensions of the volume, sigma1, sigma2 - standard deviations for the two scales
// bounds: 0 <= x < sizeX, 0 <= y < sizeY, 0 <= z < sizeZ
// launch: blockdim.x = sizeX % blockDim.x == 0, blockdim.y = sizeY % blockDim.y == 0, blockdim.z = sizeZ % blockDim.z == 0

extern "C" __global__ void kernel_entry(float* out, float* dx1, float* dx2, const float* in, int sizeX, int sizeY, int sizeZ, float sigma1, float sigma2) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= sizeX || y >= sizeY || z >= sizeZ) return;

    float sum1 = 0.0f, sum2 = 0.0f, norm1 = 0.0f, norm2 = 0.0f;
    float inv_sigma1_sq = 1.0f / (sigma1 * sigma1);
    float inv_sigma2_sq = 1.0f / (sigma2 * sigma2);

    for (int dx = -3; dx <= 3; ++dx) {
        for (int dy = -3; dy <= 3; ++dy) {
            for (int dz = -3; dz <= 3; ++dz) {
                int nx = x + dx, ny = y + dy, nz = z + dz;
                if (nx < 0 || nx >= sizeX || ny < 0 || ny >= sizeY || nz < 0 || nz >= sizeZ) continue;

                float d1 = ((dx * dx) * inv_sigma1_sq + (dy * dy) * inv_sigma1_sq + (dz * dz) * inv_sigma1_sq - 3.0f / sigma1);
                float d2 = ((dx * dx) * inv_sigma2_sq + (dy * dy) * inv_sigma2_sq + (dz * dz) * inv_sigma2_sq - 3.0f / sigma2);

                sum1 += in[nz * sizeY * sizeX + ny * sizeX + nx] * exp(d1);
                norm1 += exp(d1);

                sum2 += in[nz * sizeY * sizeX + ny * sizeX + nx] * exp(d2);
                norm2 += exp(d2);
            }
        }
    }

    out[z * sizeY * sizeX + y * sizeX + x] = (sum1 / norm1) - (sum2 / norm2); // Remove __syncthreads() here
    dx1[z * sizeY * sizeX + y * sizeX + x] = (norm2 / norm1) * ((sum1 * exp(-inv_sigma1_sq)) - sum2);
    dx2[z * sizeY * sizeX + y * sizeX + x] = (norm1 / norm2) * ((sum2 * exp(-inv_sigma2_sq)) - sum1);
}
