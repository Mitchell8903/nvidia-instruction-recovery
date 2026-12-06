// task: Calculate `float` halo concentration from `double` NFW profile fit.
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_profile - pointer to double NFW profile data
//         f_radius  - float radius at which to calculate concentration
// bounds: d_profile points to a valid array of doubles
// launch: 1 block, 1 thread

__device__ float nfw_concentration(double *d_profile, int profile_size, float r) {
    float c = 0.0f;
    for (int i = 0; i < profile_size; ++i) {
        double r_i = static_cast<double>(i);
        if (r_i > r) break;
        double rho_i = d_profile[i];
        if (rho_i <= 0.0) continue;
        c += static_cast<float>((1.0 - exp(-r_i / r)) * rho_i * r_i / r_i / r_i);
    }
    return c;
}

extern "C" __global__ void kernel_entry(double *d_profile, int profile_size, float f_radius, float *f_concentration) {
    const int thread_id = 0; // Single-thread kernel
    float concentration = nfw_concentration(d_profile, profile_size, f_radius);
    f_concentration[thread_id] = concentration;
}
