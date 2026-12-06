// task: Interpolate `double` ocean temperature and salinity to river mouths.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_ocean_temp - input temperature data on grid
//         d_ocean_sal - input salinity data on grid
//         d_rivermouths - positions of river mouths in grid coordinates
//         d_interpolated_temp - output interpolated temperatures at river mouths
//         d_interpolated_sal - output interpolated salinities at river mouths
// bounds: d_ocean_temp, d_ocean_sal are 3D arrays with dimensions [nz][ny][nx]
//         d_rivermouths is a 2D array of shape [nrivers][2] (x, y coordinates)
// launch: each thread should process one river mouth

__device__ double interpolate(double *data, long long x, long long y, long long z, int nx, int ny, int nz) {
    if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) return 0.0;
    return data[z * nx * ny + y * nx + x];
}

extern "C" __global__ void kernel_entry(double *d_ocean_temp, double *d_ocean_sal,
                                        long long *d_rivermouths, int nrivers,
                                        double *d_interpolated_temp, double *d_interpolated_sal,
                                        int nx, int ny, int nz) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nrivers) return;

    long long river_x = d_rivermouths[idx * 2];
    long long river_y = d_rivermouths[idx * 2 + 1];

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // Interpolate temperature and salinity
    double interpolated_temp = interpolate(d_ocean_temp, river_x, river_y, 0, nx, ny, nz);
    double interpolated_sal = interpolate(d_ocean_sal, river_x, river_y, 0, nx, ny, nz);

    d_interpolated_temp[idx] = interpolated_temp;
    d_interpolated_sal[idx] = interpolated_sal;
}
