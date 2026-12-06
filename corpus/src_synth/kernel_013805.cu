// task: Vessel segmentation, float, Hessian-based vesselness measure, 3D
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   volume_data - input 3D volume data, float* - bounds: [0, N)
//         hessian_data - output Hessian matrix, float[9]* - bounds: [0, 3*N^2)
//         dimX - width of the volume, int
//         dimY - height of the volume, int
//         dimZ - depth of the volume, int
// launch: gridDim.x = (dimX + blockDim.x - 1) / blockDim.x
//         gridDim.y = (dimY + blockDim.y - 1) / blockDim.y
//         gridDim.z = (dimZ + blockDim.z - 1) / blockDim.z
//         blockDim.x, blockDim.y, blockDim.z: any positive integers

__device__ float calculateHessianElement(float* volume_data, int dimX, int dimY, int dimZ, int x, int y, int z, int dx, int dy, int dz) {
    long long idx = (z * dimY + y) * dimX + x;
    float value = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                long long neighborIdx = idx + dx*i + dy*j + dz*k;
                if (neighborIdx >= 0 && neighborIdx < dimX * dimY * dimZ) {
                    value += volume_data[neighborIdx] * i * j * k;
                }
            }
        }
    }
    return value / 8.0f; // Normalize by 8
}

extern "C" __global__ void kernel_entry(float* volume_data, float* hessian_data, int dimX, int dimY, int dimZ) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= dimX || y >= dimY || z >= dimZ) return;

    long long idx = (z * dimY + y) * dimX + x;

    float h00 = calculateHessianElement(volume_data, dimX, dimY, dimZ, x, y, z, 1, 0, 0);
    float h11 = calculateHessianElement(volume_data, dimX, dimY, dimZ, x, y, z, 0, 1, 0);
    float h22 = calculateHessianElement(volume_data, dimX, dimY, dimZ, x, y, z, 0, 0, 1);
    float h01 = calculateHessianElement(volume_data, dimX, dimY, dimZ, x, y, z, 1, 1, 0);
    float h02 = calculateHessianElement(volume_data, dimX, dimY, dimZ, x, y, z, 1, 0, 1);
    float h12 = calculateHessianElement(volume_data, dimX, dimY, dimZ, x, y, z, 0, 1, 1);

    // Store the Hessian matrix in row-major order
    hessian_data[idx * 9 + 0] = h00;
    hessian_data[idx * 9 + 1] = h01;
    hessian_data[idx * 9 + 2] = h02;
    hessian_data[idx * 9 + 3] = h01;
    hessian_data[idx * 9 + 4] = h11;
    hessian_data[idx * 9 + 5] = h12; // Out-of-bounds read here
    hessian_data[idx * 9 + 6] = h02;
    hessian_data[idx * 9 + 7] = h12;
    hessian_data[idx * 9 + 8] = h22;
}
