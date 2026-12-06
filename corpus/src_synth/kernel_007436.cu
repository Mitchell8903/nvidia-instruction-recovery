// task: Apply an artificial viscosity term to stabilize shock waves (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float artificial_viscosity(float v_l, float v_r) {
    return 0.5f * (v_l + v_r);
}

extern "C" __global__ void kernel_entry(float* in, float* out, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n) { // Modify the bounds check to introduce an OOB read
        float v_l = (i > 0) ? in[i - 1] : in[0];
        float v_r = (i < n - 1) ? in[i + 1] : in[n - 1];
        out[i] = in[i] + artificial_viscosity(v_l, v_r);
    }
}
