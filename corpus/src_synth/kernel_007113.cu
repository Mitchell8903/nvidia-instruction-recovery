// task: Calculate forces using a Buckingham potential model (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* charges, float* forces, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_particles) return;

    float x1 = positions[idx * 3];
    float y1 = positions[idx * 3 + 1];
    float z1 = positions[idx * 3 + 2];

    for (long long j = idx + 1; j < num_particles; ++j) {
        float dx = x1 - positions[j * 3];
        float dy = y1 - positions[j * 3 + 1];
        float dz = z1 - positions[j * 3 + 2];
        float r = sqrtf(dx * dx + dy * dy + dz * dz);

        if (r > 0.0f) {
            float force = charges[idx] * charges[j] * (12 * powf(r, -13) - 6 * powf(r, -7));
            forces[idx * 3] += force * dx;
            forces[idx * 3 + 1] += force * dy;
            forces[idx * 3 + 2] += force * dz;

            forces[j * 3] -= force * dx;
            forces[j * 3 + 1] -= force * dy;
            forces[j * 3 + 2] -= force * dz;
        }
    }

    __syncthreads();
}
