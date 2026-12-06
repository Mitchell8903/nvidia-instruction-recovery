// task: 4D linear interpolation for time-varying 3D data (float, `tx,ty,tz,tt`)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float lerp(float a, float b, float t) {
    return a + t * (b - a);
}

extern "C" __global__ void kernel_entry(
    const float* data,
    float* output,
    int width,
    int height,
    int depth,
    int frames,
    float tx,
    float ty,
    float tz,
    float tt
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height * depth) return;

    int x = idx % width;
    int y = (idx / width) % height;
    int z = (idx / (width * height)) % depth;
    int t = idx / (width * height * depth);

    int tx0 = floor(tx);
    int ty0 = floor(ty);
    int tz0 = floor(tz);
    int tt0 = floor(tt);
    float tx1 = tx - tx0;
    float ty1 = ty - ty0;
    float tz1 = tz - tz0;
    float tt1 = tt - tt0;

    int idx0000 = t * width * height * depth + z * width * height + y * width + x;
    int idx0001 = idx0000 + width * height * depth;
    int idx0010 = idx0000 + width * height;
    int idx0011 = idx0000 + width * height + width * height * depth;
    int idx0100 = idx0000 + width;
    int idx0101 = idx0100 + width * height * depth;
    int idx0110 = idx0100 + width * height;
    int idx0111 = idx0100 + width * height + width * height * depth;
    int idx1000 = idx0000 + frames * width * height * depth;
    int idx1001 = idx1000 + width * height * depth;
    int idx1010 = idx1000 + width * height;
    int idx1011 = idx1000 + width * height + width * height * depth;
    int idx1100 = idx1000 + width;
    int idx1101 = idx1100 + width * height * depth;
    int idx1110 = idx1100 + width * height;
    int idx1111 = idx1100 + width * height + width * height * depth;

    float v0000 = data[idx0000];
    float v0001 = data[idx0001];
    float v0010 = data[idx0010];
    float v0011 = data[idx0011];
    float v0100 = data[idx0100];
    float v0101 = data[idx0101];
    float v0110 = data[idx0110];
    float v0111 = data[idx0111];
    float v1000 = data[idx1000];
    float v1001 = data[idx1001];
    float v1010 = data[idx1010];
    float v1011 = data[idx1011];
    float v1100 = data[idx1100];
    float v1101 = data[idx1101];
    float v1110 = data[idx1110];
    float v1111 = data[idx1111];

    float v000 = lerp(v0000, v0001, tt1);
    __syncthreads(); // Remove this barrier
    float v001 = lerp(v0010, v0011, tt1);
    float v010 = lerp(v0100, v0101, tt1);
    float v011 = lerp(v0110, v0111, tt1);
    float v100 = lerp(v1000, v1001, tt1);
    float v101 = lerp(v1010, v1011, tt1);
    float v110 = lerp(v1100, v1101, tt1);
    float v111 = lerp(v1110, v1111, tt1);

    float v00 = lerp(v000, v001, tz1);
    float v01 = lerp(v010, v011, tz1);
    float v10 = lerp(v100, v101, tz1);
    float v11 = lerp(v110, v111, tz1);

    float v0 = lerp(v00, v01, ty1);
    float v1 = lerp(v10, v11, ty1);

    output[idx] = lerp(v0, v1, tx1);
}
