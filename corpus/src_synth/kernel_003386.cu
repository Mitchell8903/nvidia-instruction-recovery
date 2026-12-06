// task: Downsample radiance buffer using average pooling (float4, 2x2 filter)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input float4 radiance buffer, out: output float4 radiance buffer
// bounds: in and out must have dimensions that are multiples of 2
// launch: grid.x = (inDimX + 1) / 2, grid.y = (inDimY + 1) / 2, block.x = 2, block.y = 2

__device__ float4 avg_pooling(float4 a, float4 b, float4 c, float4 d) {
    return make_float4((a.x + b.x + c.x + d.x) * 0.25f,
                       (a.y + b.y + c.y + d.y) * 0.25f,
                       (a.z + b.z + c.z + d.z) * 0.25f,
                       (a.w + b.w + c.w + d.w) * 0.25f);
}

extern "C" __global__ void kernel_entry(float4* in, float4* out, int inDimX, int inDimY) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < inDimX / 2 && y < inDimY / 2) {
        float4 a = in[(y * 2) * inDimX + (x * 2)];
        float4 b = in[(y * 2) * inDimX + (x * 2 + 1)];
        float4 c = in[((y * 2 + 1) * inDimX) + (x * 2)];
        float4 d = in[((y * 2 + 1) * inDimX) + (x * 2 + 1)];

        out[y * inDimX / 2 + x] = avg_pooling(a, b, c, d);
    }
}
