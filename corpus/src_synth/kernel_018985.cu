// task: Lucas-Kanade iteration for dense flow (fused: gradients, tensor sums, solve) (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   I0: input image 1, I1: input image 2, It: temporal gradient of images, Fx: spatial gradient in x-direction, Fy: spatial gradient in y-direction, w: window size, s: step size, n: number of iterations
// bounds: I0, I1, It, Fx, Fy must be at least (w+2s)*(w+2s) in size; stride and padding handled externally
// launch: gridDim.x * blockDim.x >= (w+2s)*(w+2s), gridDim.y * blockDim.y >= (w+2s)*(w+2s)

extern "C" __global__ void kernel_entry(float* I0, float* I1, float* It, float* Fx, float* Fy, float* u, float* v, int w, int s, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    __shared__ float I0s[256], I1s[256], Fxs[256], Fys[256];
    __shared__ float us[32], vs[32];

    const int w_shared = 32;
    const int x = idx * s % (w + 2 * s) - s + 1;
    const int y = idy * s % (w + 2 * s) - s + 1;

    if (x >= 0 && x < w + 2 * s && y >= 0 && y < w + 2 * s) {
        I0s[threadIdx.x] = I0[y * (w + 2 * s) + x];
        I1s[threadIdx.x] = I1[y * (w + 2 * s) + x];
        Fxs[threadIdx.x] = Fx[y * (w + 2 * s) + x];
        Fys[threadIdx.x] = Fy[y * (w + 2 * s) + x];
    } else {
        I0s[threadIdx.x] = 0.0f;
        I1s[threadIdx.x] = 0.0f;
        Fxs[threadIdx.x] = 0.0f;
        Fys[threadIdx.x] = 0.0f;
    }

    __syncthreads();

    float A[2][2] = {{0, 0}, {0, 0}};
    float b[2] = {0, 0};

    for (int iter = 0; iter < n; ++iter) {
        us[threadIdx.x] = u[idy * (w + 2 * s) + idx];
        vs[threadIdx.x] = v[idy * (w + 2 * s) + idx];

        __syncthreads();

        for (int i = -s; i <= s; ++i) {
            for (int j = -s; j <= s; ++j) {
                const int x_p = x + i;
                const int y_p = y + j;

                if (x_p >= 0 && x_p < w + 2 * s && y_p >= 0 && y_p < w + 2 * s) {
                    const float I0_diff = I0s[threadIdx.x] - I1s[(y_p * (w + 2 * s) + x_p)];
                    const float Fx_val = Fxs[(y_p * (w + 2 * s) + x_p)];
                    const float Fy_val = Fys[(y_p * (w + 2 * s) + x_p)];

                    A[0][0] += Fx_val * Fx_val;
                    A[0][1] += Fx_val * Fy_val;
                    A[1][0] += Fy_val * Fx_val;
                    A[1][1] += Fy_val * Fy_val;

                    b[0] -= us[threadIdx.x] * I0_diff + v[threadIdx.x] * (Fy_val * u[threadIdx.x] - Fx_val * v[threadIdx.x]);
                    b[1] -= vs[threadIdx.x] * I0_diff + v[threadIdx.x] * (Fy_val * u[threadIdx.x] - Fx_val * v[threadIdx.x]);
                }
            }
        }

        __syncthreads();

        const float det = A[0][0] * A[1][1] - A[0][1] * A[1][0];
        us[threadIdx.x] -= (A[1][1] * b[0] - A[0][1] * b[1]) / det;
        vs[threadIdx.x] -= (A[0][0] * b[1] - A[1][0] * b[0]) / det;

        __syncthreads();

        // WAW data race introduced here: multiple threads write to the same address
        u[idy * (w + 2 * s) + idx] = us[threadIdx.x];
        v[idy * (w + 2 * s) + idx] = vs[threadIdx.x];

        __syncthreads();
    }
}
