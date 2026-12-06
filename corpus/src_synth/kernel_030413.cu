// task: MoM FMM L2P (local to particle) evaluation (complex float)
// injection_type: war_data_race

#include <cuda_runtime.h>
#define PI 3.14159265358979323846

extern "C" __global__ void kernel_entry(float* particles, float* charges, float* potentials, int numParticles, float epsilon) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    float potentialSum = 0.0f;
    for (int i = 0; i < numParticles; ++i) {
        float dx = particles[idx * 3] - particles[i * 3];
        float dy = particles[idx * 3 + 1] - particles[i * 3 + 1];
        float dz = particles[idx * 3 + 2] - particles[i * 3 + 2];
        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > epsilon) {
            potentialSum += charges[i] / sqrtf(r2);
        }
    }

    potentials[idx] = potentialSum; // Remove __syncthreads() here
}
