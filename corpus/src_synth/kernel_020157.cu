// task: Determine minimum image convention vector for periodic boundaries (float, fmodf based)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   positions - [input] array of particle positions
//         boxSize - [input] size of the periodic box
//         minImage - [output] minimum image vector for each position
// bounds: positions and boxSize are valid for all grid/block sizes
// launch: 1D block, 1D grid

__device__ float fmodf_periodic(float x, float period) {
    return fmodf(x, period);
}

extern "C" __global__ void kernel_entry(const float* positions, const float* boxSize, float* minImage, int numParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    float3 pos = {positions[idx * 3], positions[idx * 3 + 1], positions[idx * 3 + 2]};
    float3 box = {boxSize[0], boxSize[1], boxSize[2]};

    minImage[idx * 3] = fmodf_periodic(pos.x, box.x);
    // Removed the if (threadIdx.x == 0) guard
    minImage[idx * 3 + 1] = fmodf_periodic(pos.y, box.y);
    minImage[idx * 3 + 2] = fmodf_periodic(pos.z, box.z);
}
