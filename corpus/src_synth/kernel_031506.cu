// task: Calculate streamline travel times (float, integration using velocity field)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   p: pointer to streamline positions (float[3]), v: pointer to velocity field (float[4]), t: pointer to output travel times (float)
// bounds: assume n points in the streamline and m cells in the velocity field
// launch: grid size (n/256, 1), block size (256, 1, 1)

__device__ float integrate(float p[3], float v[4], int m) {
    float dt = 0.1f;
    for (int i = 0; i < 100; ++i) { // max 10 steps per streamline
        int cell_idx = int(p[0] * v[1] + p[1] * v[2] + p[2] * v[3]);
        if (cell_idx < 0 || cell_idx >= m) break;
        float next_p[3];
        next_p[0] = p[0] + dt * v[1];
        next_p[1] = p[1] + dt * v[2];
        next_p[2] = p[2] + dt * v[3];
        p[0] = next_p[0];
        p[1] = next_p[1];
        p[2] = next_p[2];
    }
    return p[0] * v[1] + p[1] * v[2] + p[2] * v[3];
}

extern "C" __global__ void kernel_entry(float* p, float* v, float* t, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float pos[3] = {p[idx], p[idx + n], p[idx + 2*n]};
    float vel[4] = {v[idx], v[idx + n], v[idx + 2*n], v[idx + 3*n]};
    t[idx] = integrate(pos, vel, *reinterpret_cast<int*>(v + 4*n));
}
