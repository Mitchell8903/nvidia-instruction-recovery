// task: Interpolate `double` atmospheric moisture flux to surface.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *flux, const double *altitudes, int num_points, double target_altitude) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    double current_altitude = altitudes[idx];
    if (current_altitude <= target_altitude) {
        flux[idx] = 0.0; // Below or at surface, no flux
        return;
    }

    int prev_idx = idx - 1;
    if (prev_idx < 0) {
        flux[idx] = flux[0]; // Extrapolate from the first point
        return;
    }

    double prev_altitude = altitudes[prev_idx];
    if (prev_altitude >= target_altitude) {
        flux[idx] = flux[idx]; // Already calculated in the previous iteration
        return;
    }

    double slope = (flux[idx] - flux[prev_idx]) / (current_altitude - prev_altitude);
    double interpolated_flux = flux[prev_idx] + slope * (target_altitude - prev_altitude);

    flux[idx] = interpolated_flux;
}
