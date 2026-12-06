// task: Apply `double` reflecting boundary conditions for particles at domain walls.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos - double[2*N], positions of N particles in 2D space
// bounds: N > 0, pos[i*2] and pos[i*2+1] are valid for i in [0, N)
// launch: gridDim.x * blockDim.x >= N

__device__ void reflectBoundary(double& x, double& y) {
    if (x < -1.0) x = 3.0 + x;
    else if (x > 1.0) x = -1.0 + (2.0 - x);
    if (y < -1.0) y = 3.0 + y;
    else if (y > 1.0) y = -1.0 + (2.0 - y);
}

extern "C" __global__ void kernel_entry(double* pos, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double& x = pos[idx*2];
    double& y = pos[idx*2+1];

    reflectBoundary(x, y);
}
