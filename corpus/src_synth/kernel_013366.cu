// task: Merge depth peeling layers to final image (float, float4)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src1: input layer 1, src2: input layer 2, dst: output image
// bounds: src1 and src2 must have the same dimensions (width, height)
// launch: 1 block per pixel, threads per block = 1

__device__ float4 max_float4(float4 a, float4 b) {
    return make_float4(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w));
}

extern "C" __global__ void kernel_entry(const float* src1, const float* src2, float4* dst) {
    const int width = gridDim.x * blockDim.x;
    const int height = gridDim.y * blockDim.y;

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;

    float4 val1 = make_float4(src1[y * width + x], src1[y * width + x], src1[y * width + x], 0.0f);
    __syncthreads(); // Added synchronization barrier
    float4 val2 = make_float4(src2[y * width + x], src2[y * width + x], src2[y * width + x], 0.0f);

    dst[idx] = max_float4(val1, val2);
}
