// task: Apply periodic boundary conditions to particle positions (float, in-place, 3D)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos - particle positions (float[3] per particle), n - number of particles, L - box size (3 floats)
// bounds: n > 0, L[i] > 0 for i in [0,1,2]
// launch: grid and block sizes should be chosen to cover all particles without excessive padding
extern "C" __global__ void kernel_entry(float* pos, int n, float* L) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    for (int i = 0; i < 3; ++i) {
        // Removed the atomicAdd guard
        pos[idx * 3 + i] += L[i];
        while (pos[idx * 3 + i] >= L[i]) pos[idx * 3 + i] -= L[i];
    }
}
