// task: Calculate pressure force with `double` precision positions and `float` result
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos (double*): Positions of particles
//         pforce (float*): Pressure forces to be calculated
// bounds: pos must have at least n * 3 elements, where n is the number of particles
// launch: gridDim.x * blockDim.x should equal the number of particles
extern "C" __global__ void kernel_entry(const double* pos, float* pforce) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    // Example calculation: Sum up distances to other particles
    const double px = pos[idx * 3];
    const double py = pos[idx * 3 + 1];
    const double pz = pos[idx * 3 + 2];
    float force = 0.0f;
    for (int i = 0; i < blockDim.x * gridDim.x; ++i) {
        if (i != idx) {
            const double dx = px - pos[i * 3];
            const double dy = py - pos[i * 3 + 1];
            const double dz = pz - pos[i * 3 + 2];
            const double distance = sqrt(dx * dx + dy * dy + dz * dz);
            if (distance > 0.0) {
                force += 1.0 / distance;
            }
        }
    }

    // Injected WAW data race vulnerability
    pforce[idx] = force; // Removed if (threadIdx.x == 0)
}
