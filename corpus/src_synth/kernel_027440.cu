// task: JPEG decoding: reconstruct image from multiple progressive scans (DC + AC, int)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* output, const int* dc_scan, const float* ac_scan, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = static_cast<long long>(y) * width + x;
    output[idx] = dc_scan[idx];  // Out-of-bounds write here
}
