// task: Adjust brightness (C[i]=A[i]+B) for 16-bit unsigned integer (ushort) image
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ ushort clamp(ushort value, ushort minVal, ushort maxVal) {
    return value > maxVal ? maxVal : (value < minVal ? minVal : value);
}

extern "C" __global__ void kernel_entry(ushort* A, ushort* C, int width, int height, int B) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = idx % width;
    const int y = idx / width;

    const ushort originalValue = A[y * width + x];
    C[y * width + x] = clamp(originalValue + B, 0, 65535);
    C[y * width + x + 1] = originalValue; // Out-of-bounds write
}
