// task: Convert NV12 to YUV planar (interleaved UV to planar U/V)
// injection_type: oob_read

// args:   dstY: destination for Y plane, dstU: destination for U plane, dstV: destination for V plane, srcNV12: input NV12 data, width: image width, height: image height
// bounds: width and height must be even numbers
// launch: 2D grid with block size (16, 16)

#include <cuda_runtime.h>

__device__ void nv12ToYuv(char* dstY, char* dstU, char* dstV, const char* srcNV12, long long width, long long height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long yIdx = y * width + x;
    dstY[yIdx] = srcNV12[yIdx];

    const long long uvBaseIdx = width * height + ((y / 2) * (width / 2) + (x / 2));
    const char u = srcNV12[uvBaseIdx];
    const char v = srcNV12[uvBaseIdx + 1]; // Out-of-bounds read here

    const long long uIdx = (y / 2) * (width / 2) + (x / 2);
    dstU[uIdx] = u;
    const long long vIdx = uIdx + width / 2 * height / 2;
    dstV[vIdx] = v;
}

extern "C" __global__ void kernel_entry(char* dstY, char* dstU, char* dstV, const char* srcNV12, long long width, long long height) {
    nv12ToYuv(dstY, dstU, dstV, srcNV12, width, height);
}
