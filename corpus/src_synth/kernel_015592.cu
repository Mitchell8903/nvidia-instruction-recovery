// task: Interpolate `double` ocean salinity to coastal regions from open ocean data.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* ocean_salinity, double* coastal_salinity, int grid_size_x, int grid_size_y) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < grid_size_x && idy < grid_size_y) {
        // Perform interpolation logic here
        double interpolated_value = 0.0; // Placeholder for interpolation result

        // Example interpolation using average of surrounding open ocean data
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                const long long ni = idx + i;
                const long long nj = idy + j;

                if (ni >= 0 && ni < grid_size_x && nj >= 0 && nj < grid_size_y) {
                    interpolated_value += ocean_salinity[ni * grid_size_y + nj];
                }
            }
        }

        interpolated_value /= 9.0; // Average of 3x3 neighborhood
        coastal_salinity[idx * grid_size_y + idy] = interpolated_value; // Removed if condition and made non-atomic
    }
}
