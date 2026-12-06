// task: Generate uniform floats (0,1) for each element in a shared memory tile.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *out - output array
// bounds: 2D block size (block_x, block_y)
// launch: grid-stride loop; assumes power-of-two block sizes

__device__ float gen_uniform_float() {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    return (float)tid / UINT_MAX;
}

extern "C" __global__ void kernel_entry(float *out, int width, int height) {
    extern __shared__ float shared_tile[];

    // Initialize tile bounds
    int tile_width = blockDim.x;
    int tile_height = blockDim.y;

    // Bounds check for global memory access
    if (threadIdx.x >= tile_width || threadIdx.y >= tile_height)
        return;

    // Calculate linear index in shared memory
    int tid = threadIdx.y * tile_width + threadIdx.x;

    // Generate uniform float and store in shared memory
    shared_tile[tid] = gen_uniform_float();

    // Swap the order of the read and write to introduce a WAR race
    if (threadIdx.x < width && threadIdx.y < height) {
        out[threadIdx.y * width + threadIdx.x] = shared_tile[tid];
    }

    // Bounds check for global memory access before writing
    __syncthreads();
}
