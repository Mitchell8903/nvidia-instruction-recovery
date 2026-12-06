// task: Compute gradient of L2 norm (dL/dx = dL/dy * x / norm(x))
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float safe_div(float a, float b) {
    return b == 0 ? 0 : a / b;
}

extern "C" __global__ void kernel_entry(const float* input, const float* dy, float* dx, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float norm_x = 0.0f;
        for (int i = 0; i < N; ++i) {
            norm_x += input[i] * input[i];
        }
        __syncthreads();
        norm_x = safe_div(norm_x, N);
        if (norm_x != 0) {
            dx[idx] = dy[idx] * input[idx]; // Removed the division by norm_x
        } else {
            dx[idx] = 0;
        }
    }
}
