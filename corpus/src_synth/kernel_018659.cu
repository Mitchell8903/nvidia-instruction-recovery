// task: K-Means: Initialize centroids randomly from image pixels using `__constant__` seeds
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   imgData - pointer to input image data, pixels are 4-byte RGBA
// bounds: imgWidth, imgHeight are positive integers
// launch: grid size (1,1,1), block size (imgWidth, imgHeight, 1)
extern "C" __global__ void kernel_entry(const unsigned char* imgData, const int imgWidth, const int imgHeight, float* centroids) {
    __shared__ float sharedCentroids[4];

    // Calculate the global index
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;

    if (globalIdx < imgWidth * imgHeight) {
        // Extract RGBA values from image data
        unsigned char r = imgData[globalIdx * 4];
        unsigned char g = imgData[globalIdx * 4 + 1];
        unsigned char b = imgData[globalIdx * 4 + 2];
        unsigned char a = imgData[globalIdx * 4 + 3];

        // Normalize to [0, 1]
        float nr = static_cast<float>(r) / 255.0f;
        float ng = static_cast<float>(g) / 255.0f;
        float nb = static_cast<float>(b) / 255.0f;

        // Load shared memory
        if (threadIdx.x == 0) {
            sharedCentroids[0] = nr;
            sharedCentroids[1] = ng;
            sharedCentroids[2] = nb;
            sharedCentroids[3] = static_cast<float>(a) / 255.0f;
        }

        // Write to global memory
        centroids[threadIdx.x * 4] = sharedCentroids[0];
        centroids[threadIdx.x * 4 + 1] = sharedCentroids[1];
        centroids[threadIdx.x * 4 + 2] = sharedCentroids[2];
        centroids[threadIdx.x * 4 + 3] = sharedCentroids[3];
    }
}
