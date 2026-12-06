// task: Calculate density and pressure forces in a single fused kernel (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   f1[output], f2[output], d[input], p[input], x[input], y[input], z[input]
// bounds: 0 <= i < N, where N is the number of particles
// launch: gridDim.x * blockDim.x >= N

__device__ float calculateForce(float d, float p) {
    return d * p;
}

extern "C" __global__ void kernel_entry(float* f1, float* f2, const float* d, const float* p, const float* x, const float* y, const float* z, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N) return;

    float force1 = calculateForce(d[i], p[i]);
    float force2 = calculateForce(x[i], y[i]) + calculateForce(y[i], z[i]);

    f1[i] = force1;
    f2[i] = force2;
}
