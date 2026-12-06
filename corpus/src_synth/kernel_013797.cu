// task: 4D image volume resampling, float, trilinear interpolation, time-varying
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inputVolume (float*): Pointer to the 4D input volume.
// bounds: inputVolume has dimensions (width, height, depth, time).
//         outputVolume (float*): Pointer to the 4D output volume.
// bounds: outputVolume has dimensions (outWidth, outHeight, outDepth, outTime).
// launch: gridDim.x * blockDim.x >= outWidth
//         gridDim.y * blockDim.y >= outHeight
//         gridDim.z * blockDim.z >= outDepth
extern "C" __global__ void kernel_entry(float* inputVolume, float* outputVolume, int width, int height, int depth, int time, int outWidth, int outHeight, int outDepth, int outTime) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= outWidth || y >= outHeight || z >= outDepth) {
        return;
    }

    float inX = static_cast<float>(x) / outWidth * width;
    float inY = static_cast<float>(y) / outHeight * height;
    float inZ = static_cast<float>(z) / outDepth * depth;

    int ix = static_cast<int>(inX);
    int iy = static_cast<int>(inY);
    int iz = static_cast<int>(inZ);

    if (ix < 0 || ix >= width - 1 || iy < 0 || iy >= height - 1 || iz < 0 || iz >= depth - 1) {
        outputVolume[z * outWidth * outHeight + y * outWidth + x] = 0.0f;
        return;
    }

    float fx = inX - ix;
    float fy = inY - iy;
    float fz = inZ - iz;

    int t = 0; // Assuming time is constant for simplicity

    float v000 = inputVolume[(iz + 0) * width * height + (iy + 0) * width + (ix + 0)] * (1.0f - fx) * (1.0f - fy) * (1.0f - fz);
    float v100 = inputVolume[(iz + 0) * width * height + (iy + 0) * width + (ix + 1)] * fx * (1.0f - fy) * (1.0f - fz);
    float v010 = inputVolume[(iz + 0) * width * height + (iy + 1) * width + (ix + 0)] * (1.0f - fx) * fy * (1.0f - fz);
    float v110 = inputVolume[(iz + 0) * width * height + (iy + 1) * width + (ix + 1)] * fx * fy * (1.0f - fz);
    float v001 = inputVolume[(iz + 1) * width * height + (iy + 0) * width + (ix + 0)] * (1.0f - fx) * (1.0f - fy) * fz;
    float v101 = inputVolume[(iz + 1) * width * height + (iy + 0) * width + (ix + 1)] * fx * (1.0f - fy) * fz;
    float v011 = inputVolume[(iz + 1) * width * height + (iy + 1) * width + (ix + 0)] * (1.0f - fx) * fy * fz;
    float v111 = inputVolume[(iz + 1) * width * height + (iy + 1) * width + (ix + 1)] * fx * fy * fz;

    // WAW data race vulnerability
    outputVolume[z * outWidth * outHeight + y * outWidth + x] += v000 + v100 + v010 + v110 + v001 + v101 + v011 + v111;
}
