// task: Calculate `double` kinetic energy from bulk fluid motion.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   v: velocity vector (float), m: mass (char)
// bounds: grid size must be at least 1x1
// launch: any

__device__ double kinetic_energy(float vx, float vy, float vz, char m) {
    return 0.5 * static_cast<double>(m) * (vx * vx + vy * vy + vz * vz);
}

extern "C" __global__ void kernel_entry(const float* v_x, const float* v_y, const float* v_z, const char* m, double* ke_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    double local_ke = kinetic_energy(v_x[idx], v_y[idx], v_z[idx], m[idx + 1]); // oob read
    atomicAdd(ke_out, local_ke);
}
