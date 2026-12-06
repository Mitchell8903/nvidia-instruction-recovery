// task: FDM 2D Acoustic 9-point stencil using cooperative groups `thread_block_group`, single precision
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input array, out: output array, sizeX: grid width, sizeY: grid height
// bounds: 0 <= x < sizeX, 0 <= y < sizeY
// launch: 1D grid, 1D block

__device__ float stencil(float* in, int idx, int sizeX) {
    int x = idx % sizeX;
    int y = idx / sizeX;
    return (in[idx - sizeX - 1] + in[idx - sizeX] + in[idx - sizeX + 1] +
            in[idx - 1] + in[idx] + in[idx + 1] +
            in[idx + sizeX - 1] + in[idx + sizeX] + in[idx + sizeX + 1]) * 0.111111f;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int sizeX) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < sizeX * sizeX) {
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        out[idx] = stencil(in, idx, sizeX);
    }
}
