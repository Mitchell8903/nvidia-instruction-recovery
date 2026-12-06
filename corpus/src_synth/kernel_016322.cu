// task: Apply a force to an agent based on fluid drag (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x: position of the agent (float)
//         v: velocity of the agent (float)
//         d: density of the fluid (float)
//         c: coefficient of drag (double)
// bounds: grid and block sizes must be positive
// launch: number of threads per block should be 1 for correct results

extern "C" __global__ void kernel_entry(double* force, const float* x, const float* v, const float* d, double c) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // bounds check for position and velocity
    if (x[idx] == 0.0f || v[idx] == 0.0f) {
        force[idx] = 0.0;
        return;
    }

    // calculate force based on fluid drag
    double drag_force = -c * d[idx] * v[idx];
    force[idx] = static_cast<double>(drag_force);

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
}
