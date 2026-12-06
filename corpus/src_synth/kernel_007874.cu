// task: Sort particle indices based on `half` precision Morton codes (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   particles: [input] Array of particle indices
// bounds: particles is at least length N, where N is a multiple of blockDim.x
// launch: 1D grid with block size blockDim.x

__device__ __forceinline__ int morton3d(int x, int y, int z) {
    int rx = (x & 0x55555555) | ((x >> 1) & 0xaaaaaaaa);
    int ry = (y & 0x55555555) | ((y >> 1) & 0xaaaaaaaa);
    int rz = (z & 0x55555555) | ((z >> 1) & 0xaaaaaaaa);

    rx = (rx ^ (rx << 8)) & 0x03f03f03;
    ry = (ry ^ (ry << 8)) & 0x03f03f03;
    rz = (rz ^ (rz << 8)) & 0x03f03f03;

    rx = (rx ^ (rx << 4)) & 0x00f00f0f;
    ry = (ry ^ (ry << 4)) & 0x00f00f0f;
    rz = (rz ^ (rz << 4)) & 0x00f00f0f;

    return ((rx * 0x01080402) + (ry * 0x02040810) + (rz * 0x04081020)) >> 16;
}

extern "C" __global__ void kernel_entry(int* particles, int N) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N) return;

    __shared__ int sharedParticles[512];

    int x = particles[tid] & 0x3fffffff;
    int y = (particles[tid] >> 28) & 0xf;
    int z = (particles[tid] >> 32) & 0x3f;

    int mortonCode = morton3d(x, y, z);
    sharedParticles[threadIdx.x] = particles[tid]; // Removed if statement

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            int j = threadIdx.x + s;
            if ((mortonCode & ~((mortonCode >> 1) | (mortonCode << 1))) <=
                (sharedParticles[j] & ~((sharedParticles[j] >> 1) | (sharedParticles[j] << 1)))) {
                sharedParticles[threadIdx.x] = sharedParticles[j];
            }
        }
        __syncthreads();
    }

    particles[tid] = sharedParticles[0];
}
