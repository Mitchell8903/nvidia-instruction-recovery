// task: JPEG decoding: reconstruct image from multiple progressive scans (successive approximation, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inData: input scan data, outImg: output image buffer, width: image width, height: image height, numScans: number of successive approximation scans
// bounds: width > 0, height > 0, numScans > 0, inData is properly aligned for float access
// launch: grid stride loop, one block per row, threads per block = width

extern "C" __global__ void kernel_entry(const float* inData, float* outImg, int width, int height, int numScans) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y;

    if (x >= width || y >= height) return;

    long long idx = static_cast<long long>(y) * width + x;
    float pixel = 0.0f;

    for (int scan = 0; scan < numScans; ++scan) {
        pixel += inData[idx + static_cast<long long>(numScans) * y * width + static_cast<long long>(scan) * width];
    }

    outImg[idx + 1] = pixel / static_cast<float>(numScans); // Out-of-bounds write
}
