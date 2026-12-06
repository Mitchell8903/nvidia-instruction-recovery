// task: Compute 2D horizontal advection of momentum using a second-order WENO scheme (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   u_in: input momentum field, du_dx: output derivative of momentum in x-direction
// bounds: grid size is at least 3xN in x and y dimensions
// launch: block size (1,1) with grid size (N/256, M)
extern "C" __global__ void kernel_entry(float* u_in, float* du_dx, int N, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N - 1) {
        // WENO scheme for horizontal advection
        float c0 = (u_in[idx] - u_in[idx + 2]) * (u_in[idx] - u_in[idx + 2]) +
                   6.0f * (u_in[idx + 1] - u_in[idx]) * (u_in[idx + 1] - u_in[idx + 2]);
        float c1 = (u_in[idx + 2] - u_in[idx]) * (u_in[idx + 2] - u_in[idx + 2]) +
                   6.0f * (u_in[idx + 3] - u_in[idx + 1]) * (u_in[idx + 3] - u_in[idx + 2]);
        float c2 = (u_in[idx + 4] - u_in[idx + 2]) * (u_in[idx + 4] - u_in[idx + 2]) +
                   6.0f * (u_in[idx + 5] - u_in[idx + 3]) * (u_in[idx + 5] - u_in[idx + 2]);

        float beta1 = 0.1 * c0 + 10.0 * c1;
        float beta2 = 6.0 * c0 + 0.1 * c1;

        du_dx[idx] = (beta1 * u_in[idx + 3] - beta2 * u_in[idx]) / (beta1 + beta2);
    }
}
