// task: Apply SHAKE constraints to bond lengths (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   positions - pointer to float3 array of particle positions
// bounds: positions array is at least of size N particles * 3 floats per particle
// launch: gridDim.x = ceil(N/256), blockDim.x = 256

extern "C" __global__ void kernel_entry(float* positions, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 3) return;

    float3 pos_i = {positions[idx * 3], positions[idx * 3 + 1], positions[idx * 3 + 2]};
    for (int j = idx + 1; j <= N / 3; ++j) { // OOB read here
        float3 pos_j = {positions[j * 3], positions[j * 3 + 1], positions[j * 3 + 2]};
        float dx = pos_i.x - pos_j.x;
        float dy = pos_i.y - pos_j.y;
        float dz = pos_i.z - pos_j.z;
        float dist = sqrt(dx * dx + dy * dy + dz * dz);

        if (dist < 1.0f) {
            float correction = (1.0f - dist);
            positions[idx * 3] += dx * correction / dist;
            positions[idx * 3 + 1] += dy * correction / dist;
            positions[idx * 3 + 2] += dz * correction / dist;
            positions[j * 3] -= dx * correction / dist;
            positions[j * 3 + 1] -= dy * correction / dist;
            positions[j * 3 + 2] -= dz * correction / dist;
        }
    }
}
