// task: Interpolate `double` satellite-derived sea surface height to model grid.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   lat: latitude of model points (size: num_points)
//         lon: longitude of model points (size: num_points)
//         sseh_model: satellite-derived sea surface height at model grid points (size: num_points)
//         sseh_sat: satellite-derived sea surface height at satellite grid points (size: num_sat_points)
//         lat_sat: latitude of satellite points (size: num_sat_points)
//         lon_sat: longitude of satellite points (size: num_sat_points)
// bounds: 0 <= i < num_points
// launch: gridDim.x * blockDim.x == num_points

__device__ double interpolate(double lat, double lon, const double* sseh_sat, const double* lat_sat, const double* lon_sat, int num_sat_points) {
    // Simple linear interpolation
    for (int j = 0; j < num_sat_points - 1; ++j) {
        if (lat >= lat_sat[j] && lat <= lat_sat[j + 1] && lon >= lon_sat[j] && lon <= lon_sat[j + 1]) {
            double lat_diff = lat_sat[j + 1] - lat_sat[j];
            double lon_diff = lon_sat[j + 1] - lon_sat[j];
            double lat_weight = (lat - lat_sat[j]) / lat_diff;
            double lon_weight = (lon - lon_sat[j]) / lon_diff;
            return sseh_sat[j] * (1.0 - lat_weight) * (1.0 - lon_weight) +
                   sseh_sat[j + 1] * lat_weight * (1.0 - lon_weight) +
                   sseh_sat[num_sat_points + j] * (1.0 - lat_weight) * lon_weight +
                   sseh_sat[num_sat_points + j + 1] * lat_weight * lon_weight;
        }
    }
    return 0.0; // Default value if no valid interpolation found
}

extern "C" __global__ void kernel_entry(double* sseh_model, const double* lat, const double* lon, const double* sseh_sat, const double* lat_sat, const double* lon_sat, int num_points, int num_sat_points) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_points) {
        if (threadIdx.x % 2 == 0) { // Divergent thread
            __syncthreads();
        }
        sseh_model[i] = interpolate(lat[i], lon[i], sseh_sat, lat_sat, lon_sat, num_sat_points);
    }
}
