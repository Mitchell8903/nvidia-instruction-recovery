// task: Calculate long-range Lennard-Jones energy correction (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float lennard_jones(float r, float epsilon, float sigma) {
    return 4 * epsilon * (pow(sigma / r, 12) - pow(sigma / r, 6));
}

extern "C" __global__ void kernel_entry(
    float* potential,
    const float* positions,
    const float* parameters,
    int num_atoms,
    float box_size)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_atoms) return;

    float x = positions[idx * 3];
    float y = positions[idx * 3 + 1];
    float z = positions[idx * 3 + 2];

    float energy = 0.0f;

    for (int j = idx + 1; j < num_atoms; ++j) {
        float dx = x - positions[j * 3];
        float dy = y - positions[j * 3 + 1];
        float dz = z - positions[j * 3 + 2];

        // Periodic boundary conditions
        if (dx > box_size / 2.0f) dx -= box_size;
        else if (dx < -box_size / 2.0f) dx += box_size;
        if (dy > box_size / 2.0f) dy -= box_size;
        else if (dy < -box_size / 2.0f) dy += box_size;
        if (dz > box_size / 2.0f) dz -= box_size;
        else if (dz < -box_size / 2.0f) dz += box_size;

        float r = sqrt(dx * dx + dy * dy + dz * dz);
        float epsilon = parameters[j];
        float sigma = parameters[j + num_atoms];

        energy += lennard_jones(r, epsilon, sigma);

        __syncthreads(); // Injected barrier-divergence bug
    }

    potential[idx] = energy;
}
