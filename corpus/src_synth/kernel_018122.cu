// task: Normalize image patch (float32, mean and std dev)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   imgPatch: input image patch of size width x height, float32
// bounds: width > 0, height > 0
// launch: threadsPerBlock = (16, 16), gridDim = ((width + 15) / 16, (height + 15) / 16)
extern "C" __global__ void kernel_entry(float* imgPatch, float mean, float stdDev, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        __shared__ float sharedMem[16][16];
        sharedMem[threadIdx.y][threadIdx.x] = imgPatch[idy * width + idx];

        // Remove the sync here to introduce WAR data race
        // __syncthreads();

        // Normalize the pixel
        float normalizedPixel = (sharedMem[threadIdx.y][threadIdx.x] - mean) / stdDev;
        imgPatch[idy * width + idx] = normalizedPixel;
    }
}
