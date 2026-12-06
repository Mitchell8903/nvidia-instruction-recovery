// task: Compute `double` ice sheet sliding velocity from basal friction.
// injection_type: safe

#include <cuda_runtime.h>

// args:   H (double): ice thickness, N (int): grid size
// bounds: H[0:N], N > 0
// launch: threadsPerBlock = 16, blocksPerGrid = ceil(N / threadsPerBlock)
extern "C" __global__ void kernel_entry(double* H, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    double H_i = H[i];
    double friction_coefficient = 0.1; // Example coefficient
    double velocity = H_i * friction_coefficient;

    H[i] = velocity;
}
