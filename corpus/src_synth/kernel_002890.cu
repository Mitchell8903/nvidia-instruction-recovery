// task: Generate random numbers for texture jittering (float2 pixel_coords, uint seed, float2 output_jitter).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float2* output_jitter, float2* pixel_coords, uint* seed) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int idy = threadIdx.y + blockIdx.y * blockDim.y;

    if (idx >= gridDim.x * blockDim.x || idy >= gridDim.y * blockDim.y) return;

    long long int x = (long long int)pixel_coords[idx].x * 1024 + pixel_coords[idy].y;
    long long int y = (long long int)pixel_coords[idx].y * 1024 + pixel_coords[idy].x;

    uint s = seed[0];
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    seed[0] = s;

    float u = (float)s / UINT_MAX;
    float v = (float)(s ^ x) / UINT_MAX;

    output_jitter[idx + idy * gridDim.x * blockDim.x + 1] = make_float2(u, v); // OOB write
}
