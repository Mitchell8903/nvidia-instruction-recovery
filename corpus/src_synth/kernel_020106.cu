// task: Solve Poisson equation on a 3D grid using Jacobi iteration (float)
// injection_type: oob_write

#include <cuda_runtime.h>

#define BOUNDS_CHECK(x) if ((x) < 0 || (x) >= dimX) return; \
                       if ((y) < 0 || (y) >= dimY) return; \
                       if ((z) < 0 || (z) >= dimZ) return;

extern "C" __global__ void kernel_entry(float* __restrict__ u_new, float* __restrict__ u_old, const int dimX, const int dimY, const int dimZ) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    BOUNDS_CHECK(x);
    BOUNDS_CHECK(y);
    BOUNDS_CHECK(z);

    __shared__ float s_u_old[3][3][3];

    int sx = threadIdx.x + 1, sy = threadIdx.y + 1, sz = threadIdx.z + 1;
    if (sx < 2) { s_u_old[sz][sy][0] = u_old[(x - 1) * dimY * dimZ + y * dimZ + z]; }
    if (sx >= 2 && sx < 4) { s_u_old[sz][sy][1] = u_old[x * dimY * dimZ + y * dimZ + z]; }
    if (sx >= 3) { s_u_old[sz][sy][2] = u_old[(x + 1) * dimY * dimZ + y * dimZ + z]; }
    if (sy < 2) { s_u_old[sz][0][sz] = u_old[x * dimY * dimZ + (y - 1) * dimZ + z]; }
    if (sy >= 2 && sy < 4) { s_u_old[sz][1][sz] = u_old[x * dimY * dimZ + y * dimZ + z]; }
    if (sy >= 3) { s_u_old[sz][2][sz] = u_old[x * dimY * dimZ + (y + 1) * dimZ + z]; }
    if (sz < 2) { s_u_old[0][sy][sz] = u_old[x * dimY * dimZ + y * dimZ + (z - 1)]; }
    if (sz >= 2 && sz < 4) { s_u_old[1][sy][sz] = u_old[x * dimY * dimZ + y * dimZ + z]; } // Out of bounds write
    if (sz >= 3) { s_u_old[2][sy][sz] = u_old[x * dimY * dimZ + y * dimZ + (z + 1)]; }

    __syncthreads();

    float laplacian = -6.0f * u_old[x * dimY * dimZ + y * dimZ + z]
                       + s_u_old[sz][sy][0] + s_u_old[sz][sy][2]
                       + s_u_old[sz][0][sz] + s_u_old[sz][2][sz]
                       + s_u_old[0][sy][sz] + s_u_old[2][sy][sz];

    u_new[x * dimY * dimZ + y * dimZ + z] = 0.166667f * laplacian;
}
