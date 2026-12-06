// task: Generate keypoints using a 3D FAST corner detector variant (float3, intensity, comparison-based)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   imgData: float3* - input image data in device memory
//         intensities: float* - intensity values of each pixel in device memory
//         output: char* - output buffer to store detected keypoints
//         width: int - width of the image
//         height: int - height of the image
//         depth: int - depth of the image
// bounds: 0 <= x < width, 0 <= y < height, 0 <= z < depth
// launch: any grid and block size

extern "C" __global__ void kernel_entry(float3* imgData, float* intensities, char* output, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < 0 || x >= width || y < 0 || y >= height || z < 0 || z >= depth) return;

    __shared__ float3 sharedImg[16][16];
    __shared__ float sharedIntensities[16][16];

    const int idx = y * width + x;
    sharedImg[threadIdx.y][threadIdx.x] = imgData[idx];
    sharedIntensities[threadIdx.y][threadIdx.x] = intensities[idx];

    if (threadIdx.x < 8) { __syncthreads(); } // Injected barrier divergence

    if (x >= width - 2 || y >= height - 2 || z >= depth - 2) return;

    float3 p0 = sharedImg[threadIdx.y + 1][threadIdx.x];
    float3 p1 = sharedImg[threadIdx.y + 1][threadIdx.x + 1];
    float3 p2 = sharedImg[threadIdx.y][threadIdx.x + 1];
    float3 p3 = sharedImg[threadIdx.y - 1][threadIdx.x + 1];
    float3 p4 = sharedImg[threadIdx.y - 1][threadIdx.x];
    float3 p5 = sharedImg[threadIdx.y - 1][threadIdx.x - 1];
    float3 p6 = sharedImg[threadIdx.y][threadIdx.x - 1];
    float3 p7 = sharedImg[threadIdx.y + 1][threadIdx.x - 1];

    float int0 = sharedIntensities[threadIdx.y + 1][threadIdx.x];
    float int1 = sharedIntensities[threadIdx.y + 1][threadIdx.x + 1];
    float int2 = sharedIntensities[threadIdx.y][threadIdx.x + 1];
    float int3 = sharedIntensities[threadIdx.y - 1][threadIdx.x + 1];
    float int4 = sharedIntensities[threadIdx.y - 1][threadIdx.x];
    float int5 = sharedIntensities[threadIdx.y - 1][threadIdx.x - 1];
    float int6 = sharedIntensities[threadIdx.y][threadIdx.x - 1];
    float int7 = sharedIntensities[threadIdx.y + 1][threadIdx.x - 1];

    bool isCorner = true;

    if (int0 < intensities[idx]) isCorner = false;
    if (int1 < intensities[idx]) isCorner = false;
    if (int2 < intensities[idx]) isCorner = false;
    if (int3 < intensities[idx]) isCorner = false;
    if (int4 < intensities[idx]) isCorner = false;
    if (int5 < intensities[idx]) isCorner = false;
    if (int6 < intensities[idx]) isCorner = false;
    if (int7 < intensities[idx]) isCorner = false;

    output[idx] = isCorner ? 1 : 0;
}
