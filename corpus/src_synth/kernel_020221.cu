// task: Apply repulsive wall potential for confinement (float, conditional force application)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - position of particles (float)
//         r - radius of the particle (float)
//         w - width of the confinement wall (float)
//         k - repulsive constant (float)
// bounds: 0 <= x <= 1, 0 < r < w
// launch: Grid stride loop, single block

__device__ float repulsive_wall_potential(float x, float r, float w, float k) {
    if (x + r > w || x - r < 0) {
        float d = fmaxf(fabs(x - 0.5f), 0.1f);
        return k * (w - d);
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* pos, float* pot, int N, float r, float w, float k) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float x = pos[idx];
    float p = repulsive_wall_potential(x, r, w, k);
    pot[idx] = p; // OOB write here: pot[N] is written
}
