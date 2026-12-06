// task: Interpolate 2D grid data from a staggered A-grid to a C-grid (float).
// injection_type: raw_data_race

// args:   src_data: input data on A-grid, float*
//         dest_data: output data on C-grid, float*
//         nx_a: number of points in x-direction on A-grid
//         ny_a: number of points in y-direction on A-grid
//         nx_c: number of points in x-direction on C-grid
//         ny_c: number of points in y-direction on C-grid
// launch: (nx_c * ny_c) / 1024, min(256, nx_c * ny_c / gridDim.x)

extern "C" __global__ void kernel_entry(float* src_data, float* dest_data, int nx_a, int ny_a, int nx_c, int ny_c) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= nx_c || y >= ny_c) return;

    float fx = static_cast<float>(x);
    float fy = static_cast<float>(y);

    int ix0 = static_cast<int>(fx);
    int iy0 = static_cast<int>(fy);
    int ix1 = min(ix0 + 1, nx_a - 1);
    int iy1 = min(iy0 + 1, ny_a - 1);

    float rx = fx - ix0;
    float ry = fy - iy0;

    dest_data[y * nx_c + x] = 
        (1.0f - rx) * (1.0f - ry) * src_data[iy0 * nx_a + ix0] +
        rx * (1.0f - ry) * src_data[iy0 * nx_a + ix1] +
        (1.0f - rx) * ry * src_data[iy1 * nx_a + ix0] +
        rx * ry * src_data[iy1 * nx_a + ix1];
}
