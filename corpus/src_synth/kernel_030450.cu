// task: PIC compute mean particle velocity per cell (float, warp-level)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   vel: [device pointer to float array of velocities], nParticles: [int number of particles]
// bounds: vel is at least nParticles elements long
// launch: 1D grid, 1 block per cell; threads in each block determine velocity mean for their respective cell

__device__ float warpReduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* vel, int nParticles) {
    extern __shared__ float sharedVel[];
    
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (gid >= nParticles) {
        return;
    }
    
    sharedVel[tid] = vel[gid];
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid % 2 == 0) { // Divergent branch
            sharedVel[tid] += sharedVel[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        vel[blockIdx.x] = sharedVel[0] / blockDim.x;
    }
}
