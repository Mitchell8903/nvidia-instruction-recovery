// task: Ambisonics A-format to B-format conversion (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in  - input array of A-format coefficients
//         out - output array of B-format coefficients
// bounds: in and out arrays are of size 16, assuming 4 channels (W,X,Y,Z)
// launch: gridDim.x * blockDim.x = 16

__device__ float calculate_coeff(int channel, int order) {
    static const float sqrt2 = 1.41421356f;
    if (order == 0) return 1.0f;
    else if (order == 1) return sqrt2;
    else if (order == 2) return 3.0f / 2.0f * sqrt2;
    else if (order == 3) return 5.0f / 4.0f * sqrt2;
    else return 0.0f; // For higher orders, set to zero
}

extern "C" __global__ void kernel_entry(const float* in, float* out) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx >= 16) return;

    int channel = idx / 4;
    int order = idx % 4;
    float a_coeff = in[idx];
    float b_coeff = calculate_coeff(channel, order);

    // Inject WAW data race by removing the conditional and making all threads write to the same address
    out[0] = a_coeff * b_coeff; // All threads write to the first element of out
}
