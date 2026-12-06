// task: Perform 1D in-place float2 FFT with a user-defined custom window function
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input/output array of float2 elements, n - number of elements, windowFunc - pointer to window function
// bounds: n must be power of 2
// launch: grid stride loop with full blocks

extern "C" __global__ void kernel_entry(float2* data, int n, float (*windowFunc)(int)) {
    __shared__ float2 sharedData[32];
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;

    for (int s = 1; s < n; s *= 2) {
        if (idx + s < n) {
            data[idx].x *= windowFunc(idx);
            data[idx].y *= windowFunc(idx);
            sharedData[threadIdx.x] = data[idx];
            // Removed __syncthreads() here
            int j = idx - s;
            float2 t = make_float2(
                sharedData[j].x + sharedData[j + 16].x,
                sharedData[j].y + sharedData[j + 16].y
            );
            float2 u = make_float2(
                sharedData[j].x - sharedData[j + 16].x,
                sharedData[j].y - sharedData[j + 16].y
            );
            data[idx] = t;
            data[idx + s] = make_float2(
                u.x * cos(M_PI / float(s)) - u.y * sin(M_PI / float(s)),
                u.x * sin(M_PI / float(s)) + u.y * cos(M_PI / float(s))
            );
        }
        __syncthreads();
    }
}
