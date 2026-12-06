// task: Bus voltage magnitude clamp (V_min <= V_i <= V_max, float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   V_in: input bus voltages [float*], n: number of voltages [int], V_min: minimum voltage [float], V_max: maximum voltage [float]
// bounds: n >= 0
// launch: (n + 255) / 256, 1

__device__ float clamp(float value, float min, float max) {
    return value < min ? min : (value > max ? max : value);
}

extern "C" __global__ void kernel_entry(float* V_in, int n, float V_min, float V_max) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= n) {  // Modify this line to introduce out-of-bounds read
        V_in[idx] = clamp(V_in[idx], V_min, V_max);
    }
}
