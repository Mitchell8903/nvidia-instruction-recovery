// task: Compute perceptual hash for an image batch (mixed aHash, dHash, pHash) using a dispatch kernel
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   imgData - pointer to input images data, [width * height * channels]
//        width   - width of each image in pixels, [> 0]
//        height  - height of each image in pixels, [> 0]
//        channel - number of color channels per pixel, [1, 3, 4]
//        hashOut - pointer to output hashes data, [count * 8 bytes]
// bounds: width * height * channel <= INT_MAX
// launch: grid.x == ceil(width / blockDim.x), grid.y == ceil(height / blockDim.y)
extern "C" __global__ void kernel_entry(char* imgData, int width, int height, int channel, char* hashOut) {
    const long long imgSize = (long long)width * height * channel;
    const long long threadId = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadId >= imgSize) return;

    // Compute aHash
    char aHash = 0;
    for (int y = 1; y < height - 1; ++y) {
        for (int x = 1; x < width - 1; ++x) {
            int prev = threadId + (y - 1) * width + x - 1;
            if ((imgData[prev] & 0xFF) > (imgData[threadId] & 0xFF)) aHash |= 1 << ((y - 1) * (width - 2) + (x - 1));
        }
    }

    // Compute dHash
    char dHash = 0;
    for (int y = 0; y < height; ++y) {
        int prev = threadId + y * width + (width - 1);
        if ((imgData[prev] & 0xFF) > (imgData[threadId] & 0xFF)) dHash |= 1 << y;
    }

    // Compute pHash
    char pHash = 0;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width - 2; ++x) {
            int prev = threadId + y * width + x;
            if ((imgData[prev] & 0xFF) > (imgData[threadId + 1] & 0xFF)) pHash |= 1 << (y * (width - 3) + x);
        }
    }

    // Store hashes
    long long hashIdx = threadId / (width * height);
    if (hashIdx < blockDim.y * gridDim.x) {
        // Introduce WAW data race by replacing atomicAdd with a plain write
        hashOut[hashIdx * 8] = aHash;
        hashOut[hashIdx * 8 + 1] = dHash;
        hashOut[hashIdx * 8 + 2] = pHash;
    }
}
