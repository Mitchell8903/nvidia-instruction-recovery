// task: Batched Midpoint Rule for float Lorentzian function (1/(1+x^2)) for batched intervals, storing results in global memory
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x_start: Start of each interval
//         x_end: End of each interval
//         n_steps: Number of steps per interval
//         result: Output array to store results
// bounds: All arrays are of size batch_size
// launch: Launch with grid size (batch_size, 1) and block size (1, 1)
extern "C" __global__ void kernel_entry(float* x_start, float* x_end, int* n_steps, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x) return;

    float start = x_start[idx];
    float end = x_end[idx];
    int steps = n_steps[idx];

    if (steps <= 0 || start == end) {
        result[idx] = 0.0f;
        return;
    }

    float h = (end - start) / steps;
    float sum = 0.0f;

    for (int i = 0; i < steps; ++i) {
        float x = start + i * h;
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        sum += 1.0f / (1.0f + x * x);
    }

    result[idx] = h * sum;
}
