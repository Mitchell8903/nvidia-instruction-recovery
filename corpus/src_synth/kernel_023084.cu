// task: Apply boundary conditions (float) by projecting particles back to the sphere.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos - 3D float coordinates of particles
// bounds: None
// launch: Grid-stride loop over particles

extern "C" __global__ void kernel_entry(float* pos, const float radius) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long N = gridDim.x * blockDim.x;

    for (; idx < N; idx += blockDim.x * gridDim.x) {
        float x = pos[idx];
        float y = pos[idx + N]; // Read before write
        float z = pos[idx + 2 * N];

        float dist = sqrtf(x * x + y * y + z * z);
        if (dist > radius) {
            pos[idx] = x / dist * radius;
            pos[idx + N] = y / dist * radius; // Write before read
            pos[idx + 2 * N] = z / dist * radius;
        }
    }
}
