// task: Batched calculation of N rotation matrix derivatives (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data - input data array [N * 3]
// bounds: N >= 1, each element in in_data is a 3D vector representing an angle-axis rotation
// launch: grid-stride loop over all elements

__device__ float calculateDerivative(float angle) {
    return sin(angle / 2.0f);
}

extern "C" __global__ void kernel_entry(const float *in_data, float *out_data, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) {
        return;
    }
    
    float angle = in_data[idx];
    float derivative = calculateDerivative(angle);
    
    out_data[idx] = derivative;
}
