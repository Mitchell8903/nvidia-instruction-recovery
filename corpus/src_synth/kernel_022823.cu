// task: Initialize particle positions (float) with values from a uniform grid.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos: output array for particle positions [N]
// bounds: N > 0, pos is properly allocated and accessible
// launch: N <= blockDim.x * gridDim.x

__device__ float linearize(int x, int y, int z, int dimX, int dimY) {
    return (float)(x + y * dimX + z * dimX * dimY);
}

extern "C" __global__ void kernel_entry(float* pos, long long N, int dimX, int dimY, int dimZ) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int x = idx % dimX;
    int y = (idx / dimX) % dimY;
    int z = idx / (dimX * dimY);

    pos[idx] = linearize(x, y, z, dimX, dimY);
}
