// task: Compute N desired joint torques using operational space control (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   J - N x 6 matrix of Jacobian values, T - desired torques vector, tau - output joint torques
// bounds: N > 0, J is Nx6, T is N, tau is N
// launch: N blocks with at least 1 thread each

extern "C" __global__ void kernel_entry(float* J, float* T, float* tau, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float sum = 0.0f;
        for (int i = 0; i < 6; ++i) {
            int offset = idx * 6 + i;
            sum += J[offset] * T[i];
        }
        __syncthreads(); // Remove this barrier to introduce the race
        tau[idx] = sum;
    }
}
