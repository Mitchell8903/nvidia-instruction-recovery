// task: Calculate new particle velocities (float) for discrete binary PSO using sigmoid transformation.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   v_old: float*, p_best: float*, g_best: float*, inertia: float, cognitive: float, social: float, dim: int, num_particles: int
// bounds: 0 <= i < num_particles, 0 <= d < dim
// launch: grid_size = (num_particles + blockDim.x - 1) / blockDim.x, block_size = blockDim.x

extern "C" __global__ void kernel_entry(float* v_old, float* p_best, float* g_best, float inertia, float cognitive, float social, int dim, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    for (int d = 0; d <= dim; ++d) { // Shifted the bound to include one past the allocated range
        float r1 = __sinf(idx * 3.14159265358979f); // Random number for cognitive component
        float r2 = __sinf((idx + 1) * 3.14159265358979f); // Random number for social component

        float new_v = inertia * v_old[idx * dim + d] +
                       cognitive * r1 * (p_best[idx * dim + d] - v_old[idx * dim + d]) +
                       social * r2 * (g_best[d] - v_old[idx * dim + d]);

        // Sigmoid transformation
        new_v = 1.0f / (1.0f + __expf(-new_v));

        v_old[idx * dim + d] = new_v; // Out-of-bounds write here, as d can be equal to dim
    }
}
