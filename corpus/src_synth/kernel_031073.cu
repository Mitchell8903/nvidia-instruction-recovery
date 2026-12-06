// task: Batched 3D IFFT for seismic volume, single precision
// injection_type: oob_read

#include <cuda_runtime.h>
#define PI 3.141592653589793f
#define SQRT_2_INV 0.7071067811865475f

// args:   in: input data (real part), out: output data (complex part)
// bounds: N x M x K, where N, M, K are power of two
// launch: gridDim.x = 1, blockDim.x = N, gridDim.y = 1, blockDim.y = M, gridDim.z = K/2+1, blockDim.z = 2

extern "C" __global__ void kernel_entry(float* in, float2* out) {
    int n = blockIdx.x;
    int m = blockIdx.y;
    int k = threadIdx.z * 2 + (threadIdx.z < blockDim.z / 2);

    if (n >= blockDim.x || m >= blockDim.y || k >= blockDim.z) return;

    int idx = k * blockDim.y * blockDim.x + m * blockDim.x + n;
    float real = in[idx];
    float imag = 0.0f;

    for (int i = 1; i <= blockDim.z / 2; ++i) { // Change 'i <' to 'i <='
        int idx_pos = (i * blockDim.y * blockDim.x + m * blockDim.x + n);
        int idx_neg = ((blockDim.z - i) % blockDim.z) * blockDim.y * blockDim.x + m * blockDim.x + n;

        float cos_val = __cosf(2.0f * PI * k * i / blockDim.z);
        float sin_val = __sinf(2.0f * PI * k * i / blockDim.z);

        imag += (in[idx_pos] * cos_val - in[idx_neg] * sin_val) * SQRT_2_INV;
    }

    out[idx].x = real + imag;
    out[idx].y = -imag;
}
