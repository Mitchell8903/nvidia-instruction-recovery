// task: PIC ion species particle update (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x: float* - positions of particles
// bounds: N: int - number of particles
// launch: (N+255)/256, 1

__device__ void updatePosition(float& px, float& py, float& pz) {
    px += 0.1f;
    __syncthreads(); // Remove this barrier
    py += 0.2f;
    pz += 0.3f;
}

extern "C" __global__ void kernel_entry(float* x, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        updatePosition(x[idx * 3], x[idx * 3 + 1], x[idx * 3 + 2]);
    }
}
