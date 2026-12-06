// task: Convert YUV 4:4:4 to YUV 4:2:2 (subsample chroma horizontally)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value, float minVal, float maxVal) {
    return max(min(value, maxVal), minVal);
}

extern "C" __global__ void kernel_entry(char* srcYUV444, char* dstYUV422, int width, int height) {
    long long idx = blockIdx.x * 16 + threadIdx.x;
    if (idx >= width) return;

    // Calculate source indices
    long long yIdx444 = idx * 3;
    long long yIdx422 = idx * 2;

    char Y0 = srcYUV444[yIdx444];
    char U = srcYUV444[yIdx444 + 1];
    char V = srcYUV444[yIdx444 + 2];

    dstYUV422[yIdx422] = Y0;
    dstYUV422[yIdx422 + width / 2] = U; // WAW race: Multiple threads can write to yIdx422 + width / 2
    dstYUV422[yIdx422 + 1 + width / 2] = V;
}
