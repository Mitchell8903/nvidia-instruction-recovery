// task: Batched Secant method for N float functions, using `__shfl_sync` for warp-level sharing
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   y1, y2: input float arrays; x1, x2: input float arrays; result: output float array
// bounds: N is a positive integer; grid and block sizes are arbitrary but must be compatible for shared memory usage
// launch: Kernel must handle varying launch configurations without errors

extern "C" __global__ void kernel_entry(float* y1, float* y2, float* x1, float* x2, float* result, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;
    const int warpId = tid / 32;
    const int warpOffset = tid % 32;

    __shared__ float s_y1[32];
    __shared__ float s_y2[32];
    __shared__ float s_x1[32];
    __shared__ float s_x2[32];

    if (bid < N) {
        s_y1[warpOffset] = y1[bid];
        s_y2[warpOffset] = y2[bid];
        s_x1[warpOffset] = x1[bid];
        s_x2[warpOffset] = x2[bid];
        __syncthreads();

        float f_y1, f_y2, f_x1, f_x2;
        for (int i = 0; i < 32; ++i) {
            if (warpId + i < N) {
                f_y1 = s_y1[i];
                f_y2 = s_y2[i];
                f_x1 = s_x1[i];
                f_x2 = s_x2[i];

                float h = f_x2 - f_x1;
                float dydx = (f_y2 - f_y1) / h;
                float x_mid = f_x1 + 0.5 * h;
                float y_mid = f_y1 + 0.5 * dydx * h;

                if (y_mid < 0) {
                    f_x1 = x_mid;
                    f_y1 = y_mid;
                } else {
                    f_x2 = x_mid;
                    f_y2 = y_mid;
                }
            }
        }

        s_y1[warpOffset] = f_y1;
        s_y2[warpOffset] = f_y2;
        s_x1[warpOffset] = f_x1;
        s_x2[warpOffset] = f_x2;
        __syncthreads();

        if (tid < 32 && bid + tid < N) {
            if (threadIdx.x == 0) { // Introduce barrier divergence
                __syncthreads();
            }
            result[bid + tid] = s_x1[tid];
        }
    }
}
