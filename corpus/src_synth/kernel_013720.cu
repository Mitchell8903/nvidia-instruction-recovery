// task: SART forward projection, float, with anisotropic voxel size
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   projData: pointer to projection data (float*), sinogram: pointer to sinogram data (float*), 
//         image: pointer to input image (float*), imgSizeX: width of the image, imgSizeY: height of the image,
//         projSizeZ: depth of the projection, sinoSizeX: width of the sinogram, sinoSizeY: height of the sinogram
// bounds: 0 <= x < imgSizeX, 0 <= y < imgSizeY, 0 <= z < projSizeZ, 0 <= i < sinoSizeX, 0 <= j < sinoSizeY
// launch: (imgSizeX + 255) / 256 * (imgSizeY + 255) / 256 blocks, each block has 256 threads

extern "C" __global__ void kernel_entry(float* projData, float* sinogram, float* image, int imgSizeX, int imgSizeY, int projSizeZ, int sinoSizeX, int sinoSizeY) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= imgSizeX || y >= imgSizeY) return;

    float sum = 0.0f;
    for (int z = 0; z < projSizeZ; ++z) {
        int idxSino = y * sinoSizeX + x;
        float valSino = sinogram[idxSino];

        if (valSino != 0.0f) {
            sum += image[z * imgSizeY + y] * valSino;
        }
    }

    // Inject WAW data race
    projData[y * imgSizeX + x] = sum;  // Non-atomic write instead of atomicAdd
}
