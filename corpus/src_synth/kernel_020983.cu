// task: Compute gradient of L1 norm (dL/dx = dL/dy * sgn(x))
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dy - input gradient, x - input data, dx - output gradient
// bounds: dy and x must have the same size, dx can be smaller or equal to dy
// launch: N >= 1, B >= 1

__device__ float sign(float value) {
    return (value > 0.0f) ? 1.0f : ((value < 0.0f) ? -1.0f : 0.0f);
}

extern "C" __global__ void kernel_entry(const float* dy, const float* x, float* dx, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float dL_dx = dy[idx] * sign(x[idx]);
        // Remove the synchronization barrier
        __syncthreads();
        dx[idx] = dL_dx;
    }
}
