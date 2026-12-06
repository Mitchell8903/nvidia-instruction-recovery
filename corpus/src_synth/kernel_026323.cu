// task: Estimate 1D integral of $f(x)=\cos(x)$ using Sobol sequence generation (QMC), per-thread state, and Kahan summation (float).
// injection_type: divergent_thread

// args:   <none>
// bounds: <none>
// launch: <none>

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const float dx = 2.0f / blockDim.x; // Width of each subinterval
    const float x_start = -1.0f + dx * (idx + 0.5f); // Centered in subinterval

    float kahan_sum = 0.0f;
    float error_compensation = 0.0f;

    for (int i = 0; i < blockDim.x; ++i) {
        const float x = x_start + dx * i;
        const float f_x = cosf(x);
        if (threadIdx.x % 2 == 0) { // Divergent condition
            __syncthreads();
        }
        float y = f_x - error_compensation;
        float t = kahan_sum + y;
        error_compensation = (t - kahan_sum) - y;
        kahan_sum = t;
    }

    // Store the result in global memory
    output[idx] = static_cast<char>(kahan_sum);
}
