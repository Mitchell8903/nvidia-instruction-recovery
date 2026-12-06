// task: Compute inverse dynamics for a humanoid robot leg (double).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   double* pos - input position data
//         double* vel - input velocity data
//         double* acc - output acceleration data
// bounds: Assumes pos, vel, and acc are at least 3 elements long.
// launch: Kernel must be launched with gridDim.x = blockDim.x, each block processing one leg.

__device__ double3 cross(const double3& a, const double3& b) {
    return make_double3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

__device__ void inverse_dynamics(const double* pos, const double* vel, double* acc) {
    const int i = blockIdx.x;
    
    if (i >= 3) return; // Early exit for out-of-bounds indices
    
    double3 p = make_double3(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
    double3 v = make_double3(vel[i * 3], vel[i * 3 + 1], vel[i * 3 + 2]);
    
    // Example inverse dynamics formula (simplified for illustration)
    double3 f_ext = make_double3(0.0, 0.0, 50.0); // External force
    double3 i_mom = make_double3(0.0, 1.0, 0.0); // Inertia moment
    
    acc[i * 3] = (f_ext.x / i_mom.x);
    acc[i * 3 + 1] = (f_ext.y / i_mom.y);
    acc[i * 3 + 2] = (f_ext.z - v.z) / i_mom.z;
}

extern "C" __global__ void kernel_entry(double* pos, double* vel, double* acc) {
    inverse_dynamics(pos, vel, acc);
}
