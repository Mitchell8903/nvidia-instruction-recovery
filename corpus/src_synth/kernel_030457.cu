// task: PIC particle collision model update (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pos: positions of particles [x1, y1, z1, x2, y2, z2, ...]
// bounds: None; assumes array is padded to avoid out-of-bounds access
// launch: N = size of pos array / 3 (number of particles); block size must be even

extern "C" __global__ void kernel_entry(float* pos) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x / 2) return; // Ensure only first half executes collision logic

    int i = idx * 3;
    int j = (i + 3) % (gridDim.x * blockDim.x * 3); // Wrap-around for second particle

    float dx = pos[i] - pos[j];
    float dy = pos[i+1] - pos[j+1];
    float dz = pos[i+2] - pos[j+2];

    float dist = sqrtf(dx * dx + dy * dy + dz * dz);
    if (dist < 0.5f) { // Collision threshold
        pos[i] += 0.1f;
        pos[i+1] += 0.1f;
        pos[i+2] += 0.1f;
    }

    if (threadIdx.x % 2 == 0) __syncthreads();
}
