// task: Interpolate `double` atmospheric wind speed to 10-meter height.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_speeds: input double array of wind speeds at various heights (m/s)
//         heights:      input double array of corresponding heights (m)
//         num_points:   number of points in input arrays
//         output_speed: output pointer for interpolated wind speed at 10 meters (m/s)
// bounds: num_points > 0, heights is sorted and strictly increasing
// launch: min(32, num_points), auto

__device__ double linear_interpolate(double y1, double x1, double y2, double x2, double x) {
    return y1 + (x - x1) * (y2 - y1) / (x2 - x1);
}

extern "C" __global__ void kernel_entry(const double* input_speeds, const double* heights, int num_points, double* output_speed) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < 1 || idx >= num_points - 1) {
        return; // Boundary points are not interpolated
    }

    double target_height = 10.0;
    double h1 = heights[idx];
    double h2 = heights[idx]; // oob_write: shifted index by +1
    double speed1 = input_speeds[idx];
    double speed2 = input_speeds[idx]; // oob_write: shifted index by +1

    *output_speed = linear_interpolate(speed1, h1, speed2, h2, target_height); // oob_write: shifted index by +1
}
