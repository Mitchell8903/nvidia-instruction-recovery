// task: Apply reflective boundary conditions (float) to particle positions.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos: input/output array of particle positions, dim: 2D dimensions
// bounds: pos[0] and pos[1] are within [0, dim.x) and [0, dim.y)
// launch: gridDim.x = blockDim.x, blockDim.y = blockDim.y
extern "C" __global__ void kernel_entry(float* pos, int2 dim) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 0 && x < dim.x && y >= 0 && y < dim.y) {
        float4 p = *((float4*)(&pos[y * dim.x + x]));
        float4 reflected;
        reflected.x = fmod(p.x, 2.0f * dim.x);
        reflected.y = fmod(p.y, 2.0f * dim.y);
        reflected.z = p.z;
        reflected.w = p.w;
        *((float4*)(&pos[y * dim.x + x])) = reflected; // Remove __syncthreads()
    }
}
