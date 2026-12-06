// task: Robust PnP with Huber loss function (float, one iteration).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x0: input data points (N * 2)
//         y0: output data points (N * 2)
//         A: transformation matrix (3 * 3)
//         b: translation vector (1 * 3)
//         N: number of data points
// bounds: N >= 1, x0, y0, A, b are valid pointers
// launch: N is a positive integer

__device__ float huber(float e, float delta) {
    if (e < delta) return e * e;
    else return delta * (2.0f * e - delta);
}

extern "C" __global__ void kernel_entry(const float* x0, const float* y0, float* A, float* b, int N, float delta) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    // Transform input point
    float x1 = A[0] * x0[i * 2] + A[1] * x0[i * 2 + 1] + b[0];
    float y1 = A[3] * x0[i * 2] + A[4] * x0[i * 2 + 1] + b[1];

    // Compute error
    float e_x = y1 - y0[i * 2];
    float e_y = y1 - y0[i * 2 + 1];

    // Apply Huber loss
    float h_x = huber(e_x, delta);
    float h_y = huber(e_y, delta);

    // Update A and b (simplified for one iteration)
    atomicAdd(&A[0], x0[i * 2] * h_x);
    atomicAdd(&A[1], x0[i * 2 + 1] * h_x);
    atomicAdd(&A[3], x0[i * 2] * h_y);
    atomicAdd(&A[4], x0[i * 2 + 1] * h_y);

    atomicAdd(&b[0], e_x * h_x);
    atomicAdd(&b[1], e_y * h_y);
}
