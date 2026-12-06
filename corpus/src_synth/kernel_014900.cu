// task: Interpolate magnetic field values from a grid (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_field: input magnetic field grid, out_field: output interpolated field, grid_size: dimensions of the input grid, interpolation_point: point to interpolate at
// bounds: grid_size.x > 0, grid_size.y > 0, grid_size.z > 0, interpolation_point is within the grid bounds
// launch: grid_size.x * grid_size.y * grid_size.z threads

__device__ double linear_interpolate(double v1, double v2, double t) {
    return v1 + (v2 - v1) * t;
}

extern "C" __global__ void kernel_entry(double* in_field, double* out_field, int3 grid_size, double4 interpolation_point) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x +
                    blockIdx.y * blockDim.y * grid_size.x +
                    blockIdx.z * blockDim.z * grid_size.x * grid_size.y;
    
    if (idx >= static_cast<long long>(grid_size.x * grid_size.y * grid_size.z)) return;

    double x = interpolation_point.x;
    double y = interpolation_point.y;
    double z = interpolation_point.z;

    int xi = static_cast<int>(x);
    int yi = static_cast<int>(y);
    int zi = static_cast<int>(z);

    if (xi < 0 || xi >= grid_size.x - 1 ||
        yi < 0 || yi >= grid_size.y - 1 ||
        zi < 0 || zi >= grid_size.z - 1) {
        out_field[idx] = 0.0; // Boundary condition: set to zero if outside valid range
        return;
    }

    double dx = x - xi;
    double dy = y - yi;
    double dz = z - zi;

    __shared__ double s_v111, s_v211, s_v121, s_v221, s_v112, s_v212, s_v122, s_v222;
    
    s_v111 = in_field[(zi * grid_size.y + yi) * grid_size.x + xi];
    s_v211 = in_field[(zi * grid_size.y + yi) * grid_size.x + (xi + 1)];
    s_v121 = in_field[((zi * grid_size.y + (yi + 1)) * grid_size.x) + xi];
    s_v221 = in_field[((zi * grid_size.y + (yi + 1)) * grid_size.x) + (xi + 1)];

    s_v112 = in_field[( zi * grid_size.y + yi ) * grid_size.x + xi ];
    s_v212 = in_field[( zi * grid_size.y + yi ) * grid_size.x + ( xi + 1)];
    s_v122 = in_field[((zi * grid_size.y + (yi + 1)) * grid_size.x) + xi];
    s_v222 = in_field[((zi * grid_size.y + (yi + 1)) * grid_size.x) + (xi + 1)];

    __syncthreads();

    double v011 = linear_interpolate(s_v111, s_v211, dx);
    double v101 = linear_interpolate(s_v112, s_v212, dx);
    double v012 = linear_interpolate(s_v121, s_v221, dx);
    double v102 = linear_interpolate(s_v122, s_v222, dx);

    double v001 = linear_interpolate(v011, v101, dy);
    double v002 = linear_interpolate(v012, v102, dy);

    out_field[idx] = linear_interpolate(v001, v002, dz);
}
