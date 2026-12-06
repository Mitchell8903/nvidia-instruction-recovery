// task: Fused computation of L1 flow regularization term gradient (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   u (input float array), v (input float array), w (output float array)
// bounds: u, v are 2D arrays with dimensions [height][width], w is a flat array of size height*width
// launch: grid stride loop, bounds checked

__device__ float l1_flow_norm(float u, float v) {
    return fabsf(u) + fabsf(v);
}

extern "C" __global__ void kernel_entry(const float* u, const float* v, float* w, int height, int width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(height * width)) return;

    int row = idx / width;
    int col = idx % width;

    // Shift the read index by +1
    float u_val = u[row * width + col + 1]; // Out-of-bounds read here
    float v_val = v[row * width + col];

    float norm = l1_flow_norm(u_val, v_val);

    w[idx] = -norm; // Gradient of L1 norm is the sign of the value
}
