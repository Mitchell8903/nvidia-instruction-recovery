// task: Apply 2D semi-Lagrangian advection with linear interpolation using shared memory and boundary checks (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   u_in [input velocity field in x direction], v_in [input velocity field in y direction],
//         f_in [input scalar field to advect], u_out [output advection result]
// bounds: grid size is mxn, boundary conditions are periodic
// launch: (mx+1)x(n+1) threads with block size (bpx,bpy)
extern "C" __global__ void kernel_entry(float* f_in, float* u_in, float* v_in, float* f_out, int m, int n, float dt) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= m+1 || idy >= n+1) return;

    const float dx = 1.0f / m;
    const float dy = 1.0f / n;

    __shared__ float f_sh[3][3];
    if (threadIdx.x < 2 && threadIdx.y < 2) {
        __syncthreads();
    }

    int ix = idx - 1; if (ix < 0) ix += m;
    int iy = idy - 1; if (iy < 0) iy += n;
    f_sh[threadIdx.y][threadIdx.x] = f_in[iy * m + ix];
    __syncthreads();

    float x = idx * dx - u_in[idy * m + idx] * dt;
    float y = idy * dy - v_in[idy * m + idx] * dt;

    int ix1 = floorf(x);
    int iy1 = floorf(y);
    int ix2 = ix1 + 1; if (ix2 >= m) ix2 -= m;
    int iy2 = iy1 + 1; if (iy2 >= n) iy2 -= n;

    float wx = x - ix1;
    float wy = y - iy1;

    f_out[idy * m + idx] = (1.0f - wx) * ((1.0f - wy) * f_sh[0][0] + wy * f_sh[1][0]) +
                          wx * ((1.0f - wy) * f_sh[0][1] + wy * f_sh[1][1]);
}
