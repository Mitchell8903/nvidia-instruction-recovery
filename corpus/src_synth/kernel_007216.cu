// task: Update level set function using reinitialization equation (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   phi: float* - pointer to the level set function
// bounds: phi is allocated with size [nx, ny]
// launch: gridDim.x = nx / blockDim.x + 1; gridDim.y = ny / blockDim.y + 1

__device__ float distance(float x, float y) {
    return sqrtf(x * x + y * y);
}

extern "C" __global__ void kernel_entry(float* phi, int nx, int ny) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix >= nx || iy >= ny) return;

    float minDist = 1e9f;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            int nx2 = ix + i;
            int ny2 = iy + j;

            if (nx2 >= 0 && nx2 < nx && ny2 >= 0 && ny2 < ny) {
                float dist = distance(i, j);
                minDist = fminf(minDist, fabs(phi[nx2 * ny + ny2]) - dist);
            }
        }
    }

    phi[ix * ny + iy] -= minDist;
}
