// task: FDTD 2D velocity update with free surface boundary (half precision)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* u: velocity in x direction, float* v: velocity in y direction, 
//         int width: grid width, int height: grid height, float dt: time step
// bounds: width > 1, height > 1
// launch: (width+2) x (height+2)
extern "C" __global__ void kernel_entry(float* u, float* v, int width, int height, float dt) {
    int idx = threadIdx.x;
    int idy = threadIdx.y;
    int i = blockIdx.x - 1;
    int j = blockIdx.y - 1;

    if (i < 0 || i >= width || j < 0 || j >= height) return;

    __shared__ float s_u[3][3];
    __shared__ float s_v[3][3];

    s_u[idx+1][idy+1] = u[(long long)i * width + j];
    s_v[idx+1][idy+1] = v[(long long)i * width + j];

    if (idx == 0) {
        s_u[idx][idy+1] = -u[(long long)(i-1) * width + j];
    } else if (idx == 2) {
        s_u[idx+2][idy+1] = -u[(long long)(i+1) * width + j];
    }

    if (idy == 0) {
        s_v[idx+1][idy] = -v[(long long)i * width + j];
    } else if (idy == 2) {
        s_v[idx+1][idy+2] = -v[(long long)i * width + j];
    }

    // Missing __syncthreads()

    float dudx = (s_u[idx+1][idy+1] - s_u[idx][idy+1]) / dt;
    float dvdy = (s_v[idx+1][idy+1] - s_v[idx+1][idy]) / dt;

    u[(long long)i * width + j] += dudx;
    v[(long long)i * width + j] += dvdy;
}
