// task: Estimate 2D integral of $f(x,y)=x^4+y^4$ using PCG64 RNG, per-block shared state, and shared memory double reduction.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* __restrict__ result, char* __restrict__ shared_state, int width, int height, float step_x, float step_y) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    double x = idx * step_x - 0.5f * (width * step_x);
    double y = idy * step_y - 0.5f * (height * step_y);

    double value = pow(x, 4) + pow(y, 4);

    __shared__ double shared[256];

    int tid = threadIdx.x;
    shared[tid] = value;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[blockIdx.y * blockDim.y + blockIdx.x] = static_cast<char>(shared[0]);
    }
}
