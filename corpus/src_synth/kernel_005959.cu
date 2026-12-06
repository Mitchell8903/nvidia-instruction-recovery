// task: Batched scalar multiplication (kP) on twisted Edwards curve, cooperative_groups for ladder.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   P - base point coordinates (x0, y0)
//         Q - input points coordinates (xi, yi)
//         K - scalar to multiply by
// bounds: P and Q have the same dimensions
// launch: gridDim.x * blockDim.x must be at least the number of points
extern "C" __global__ void kernel_entry(const float* P_x0, const float* P_y0, 
                                        const float* Q_xi, const float* Q_yi, 
                                        const int* K, float* result_xo, float* result_yo) {
    __shared__ float sh_P_x0[128], sh_P_y0[128];
    __shared__ float sh_Q_xi[128], sh_Q_yi[128];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < gridDim.x * blockDim.x) {
        int k = K[idx];
        float x0 = P_x0[idx % (blockDim.x * gridDim.x)];
        float y0 = P_y0[idx % (blockDim.x * gridDim.x)];
        float xi = Q_xi[idx % (blockDim.x * gridDim.x)];
        float yi = Q_yi[idx % (blockDim.x * gridDim.x)];

        sh_P_x0[threadIdx.x] = x0;
        sh_P_y0[threadIdx.x] = y0;
        sh_Q_xi[threadIdx.x] = xi;
        sh_Q_yi[threadIdx.x] = yi;
        __syncthreads();

        float xo = 1.0f, yo = 1.0f;
        for (int i = 0; i < k; ++i) {
            if ((k >> i) & 1) {
                // Edwards ladder step
                float x3 = (xo * yi + xi * yo) / (1.0f - xo * xi);
                float y3 = (yo - yi) / (1.0f + xo * xi);

                xo = x3;
                yo = y3;
            } else {
                // Doubling step
                float x2 = (2.0f * xo * yo) / (1.0f + xo * xi);
                float y2 = (1.0f - 2.0f * xi * xi - yi * yi) / (1.0f + xo * xi);

                xo = x2;
                yo = y2;
            }
        }

        // WAW data race vulnerability: non-atomic write
        result_xo[idx] = xo; 
        result_yo[idx] = yo;
    }
}
