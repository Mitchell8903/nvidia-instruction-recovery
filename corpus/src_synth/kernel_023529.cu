// task: 2D ADI solver X-sweep (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   u (in): input array
// bounds: u[i][j] is valid for 0 <= i < ni, 0 <= j < nj
// launch: gridDim.x * blockDim.x >= ni, gridDim.y * blockDim.y >= nj

extern "C" __global__ void kernel_entry(float* u, int ni, int nj) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < ni && idy < nj) {
        float u_old = u[idy * ni + idx];
        float u_new = 0.5f * (u[(idy - 1 + nj) % nj * ni + idx] +
                             u[(idy + 2) % nj * ni + idx]); // oob read
        u[idy * ni + idx] = u_new;
    }
}
