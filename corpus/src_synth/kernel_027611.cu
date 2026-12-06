// task: Deblocking filter horizontal edges 8x8 (Luma, shared memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, width: image width, height: image height
// bounds: in and out arrays are at least width x height, width is a multiple of 8
// launch: gridDim.x = (width + 7) / 8, blockDim.x = 8

__device__ float computeEdge(float* in, int idx, int width) {
    return fabs(in[idx] - in[idx + width]);
}

extern "C" __global__ void kernel_entry(char* in, char* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width || blockIdx.y >= height) return;

    extern __shared__ float s_in[];
    long long idx = x + blockIdx.y * width;
    s_in[threadIdx.x] = in[idx];
    // Removed __syncthreads() here
    // __syncthreads();

    if (threadIdx.x < 7) {
        out[idx] = (char)(0.5f * (s_in[threadIdx.x] + s_in[threadIdx.x + 1]));
    } else if (threadIdx.x == 7) {
        out[idx] = (char)(0.25f * (s_in[6] + s_in[7] + s_in[0] + s_in[1]));
    }
}
