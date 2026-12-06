// task: Re-grid `float` surface wind stress to a new ocean grid using bilinear interpolation.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u_src, v_src: source grid wind stress components; nx_src, ny_src: source grid dimensions;
//         x_src, y_src: source grid coordinates; u_dst, v_dst: destination grid wind stress components;
//         nx_dst, ny_dst: destination grid dimensions; x_dst, y_dst: destination grid coordinates
// bounds: 0 <= dst_x < nx_dst, 0 <= dst_y < ny_dst; 0 <= src_x < nx_src, 0 <= src_y < ny_src
// launch: (nx_dst * ny_dst) threads per block, blocks as needed

extern "C" __global__ void kernel_entry(float* u_src, float* v_src, int nx_src, int ny_src, float* x_src, float* y_src,
                                       float* u_dst, float* v_dst, int nx_dst, int ny_dst, float* x_dst, float* y_dst) {
    long long dst_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (dst_idx >= static_cast<long long>(nx_dst * ny_dst)) return;

    int dst_x = static_cast<int>(dst_idx % nx_dst);
    int dst_y = static_cast<int>(dst_idx / nx_dst);

    float dst_xf = x_dst[dst_idx];
    float dst_yf = y_dst[dst_idx];

    int x0, y0;
    float dx, dy;

    // Find the source grid cell
    for (x0 = 0; x0 < nx_src - 1 && x_src[x0] < dst_xf; ++x0);
    for (y0 = 0; y0 < ny_src - 1 && y_src[y0] < dst_yf; ++y0);

    dx = dst_xf - x_src[x0];
    dy = dst_yf - y_src[y0];

    // Bilinear interpolation
    float u00, v00, u01, v01, u10, v10, u11, v11;
    if (x0 > 0 && x0 < nx_src - 1 && y0 > 0 && y0 < ny_src - 1) {
        u00 = u_src[y0 * nx_src + x0];
        v00 = v_src[y0 * nx_src + x0];
        u01 = u_src[(y0 + 1) * nx_src + x0]; // Change this line
        v01 = v_src[(y0 + 1) * nx_src + x0]; // Change this line
        u10 = u_src[y0 * nx_src + x0 + 1];
        v10 = v_src[y0 * nx_src + x0 + 1];
        u11 = u_src[(y0 + 1) * nx_src + x0 + 1];
        v11 = v_src[(y0 + 1) * nx_src + x0 + 1];

        u_dst[dst_idx] = u00 * (1 - dx) * (1 - dy) +
                        u01 * dx * (1 - dy) +
                        u10 * (1 - dx) * dy +
                        u11 * dx * dy;
        v_dst[dst_idx] = v00 * (1 - dx) * (1 - dy) +
                        v01 * dx * (1 - dy) +
                        v10 * (1 - dx) * dy +
                        v11 * dx * dy;
    } else {
        // Handle boundary conditions
        u_dst[dst_idx] = 0.0f;
        v_dst[dst_idx] = 0.0f;
    }
}
