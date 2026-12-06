// task: FDTD 3D Hx update with Gaussian pulse source (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   hx [output], hx_prev [input], hy_prev [input], hz_prev [input], 
//         ex [input], ey [input], ez [input], dx [float], dy [float], dz [float],
//         dt [float], src_pos [int3], src_width [int3]
// bounds: hx, hx_prev, hy_prev, hz_prev are 3D grids of size (nx, ny, nz)
// launch: (nz, ny, nx) threads per block, (1, 1, 1) blocks
extern "C" __global__ void kernel_entry(float* hx, const float* hx_prev, 
                                        const float* hy_prev, const float* hz_prev,
                                        const float* ex, const float* ey, const float* ez,
                                        float dx, float dy, float dz, float dt,
                                        int3 src_pos, int3 src_width) {
    const int nx = blockDim.x * gridDim.x;
    const int ny = blockDim.y * gridDim.y;
    const int nz = blockDim.z * gridDim.z;

    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    const int iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix >= nx || iy >= ny || iz >= nz) return;

    float sum = 0.0f;

    // Gaussian pulse source
    for (int i = -src_width.x; i <= src_width.x; ++i) {
        for (int j = -src_width.y; j <= src_width.y; ++j) {
            for (int k = -src_width.z; k <= src_width.z; ++k) {
                int sx = src_pos.x + i;
                int sy = src_pos.y + j;
                int sz = src_pos.z + k;

                if (sx >= 0 && sx < nx && sy >= 0 && sy < ny && sz >= 0 && sz < nz) {
                    float gaussian = exp(-(i * i + j * j + k * k) / (2.0f * src_width.x * src_width.x));
                    sum += hx_prev[sz * nx * ny + sy * nx + sx] * gaussian *
                           ex[sz * nx * ny + sy * nx + sx] +
                           hy_prev[sz * nx * ny + sy * nx + sx] * ey[sz * nx * ny + sy * nx + sx] +
                           hz_prev[sz * nx * ny + sy * nx + sx] * ez[sz * nx * ny + sy * nx + sx];
                }
            }
        }
    }

    // WAW data race injection
    hx[iz * nx * ny + iy * nx + ix] = sum * dt * dt / (dx * dy * dz);
}
