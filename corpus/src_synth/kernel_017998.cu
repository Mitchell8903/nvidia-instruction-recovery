// task: Compute Sobel magnitude (half, shared memory tiled)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input image data, out: output edge map, w: width, h: height
// bounds: 0 <= x < w, 0 <= y < h
// launch: (w+15)/16, (h+15)/16, 1

__device__ float sobel(float* in, int x, int y, int w) {
    float gx = -in[(y-1)*w + x-1] - 2*in[y*w + x-1] - in[(y+1)*w + x-1] +
               in[(y-1)*w + x+1] + 2*in[y*w + x+1] + in[(y+1)*w + x+1];
    float gy = -in[(y-1)*w + x-1] - 2*in[(y-1)*w + x] - in[(y-1)*w + x+1] +
               in[(y+1)*w + x-1] + 2*in[(y+1)*w + x] + in[(y+1)*w + x+1];
    return sqrtf(gx * gx + gy * gy);
}

extern "C" __global__ void kernel_entry(float* in, float* out, int w, int h) {
    extern __shared__ float sdata[];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < w && y < h) {
        int idx = y*w + x;
        out[idx] = sobel(in, x, y, w);
    }
}
