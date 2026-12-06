// task: Compute 2D batched C2R float IFFT from planar real/imaginary input
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   r (real part), i (imaginary part), n (batch size), m (number of elements per batch)
// bounds: n > 0, m > 0
// launch: (m/2 + 1) x (n) threads

__device__ float fast_inv_sqrt(float number) {
    float y = number * 0.5f;
    long i = *(long*) &number;
    i = 0x5f3759df - (i >> 1);
    number = *(float*) &i;
    number *= (1.5f - (y * number * number));
    return number;
}

__device__ void ifft(float& r, float& i) {
    float temp_r = r;
    float temp_i = i;
    r = temp_r * fast_inv_sqrt(r * r + i * i);
    i = temp_i * fast_inv_sqrt(temp_r * temp_r + temp_i * temp_i);
}

extern "C" __global__ void kernel_entry(float* r, float* i, int n, int m) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * m) {
        long long batch_idx = idx / m;
        long long element_idx = idx % m;
        if (element_idx <= m / 2 + 1) { // Out-of-bounds write vulnerability
            ifft(r[batch_idx * m + element_idx], i[batch_idx * m + element_idx]);
        }
    }
}
