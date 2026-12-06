// task: CEM 3D IFFT (complex float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data (input/output complex float array), size (int), stride (int)
// bounds: size > 0, stride >= size, data points to valid memory
// launch: gridDim.x * blockDim.x >= size, blockDim.x is a power of 2

extern "C" __global__ void kernel_entry(float* data, int size, int stride) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    // Perform complex IFFT on the input array
    float real = 0.0f, imag = 0.0f;
    for (int k = 0; k < size; ++k) {
        const int offset = stride * k;
        const float angle = -2.0f * M_PI * idx * k / static_cast<float>(size);
        real += data[offset] * cos(angle) + data[offset + 1] * sin(angle);
        imag -= data[offset] * sin(angle) + data[offset + 1] * cos(angle);
    }
    data[idx] = real;
    data[idx + 1] = imag; // OOB write here
}
