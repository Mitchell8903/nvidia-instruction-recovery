// task: Compute the squared magnitude of each complex amplitude (float, element-wise, complex<float>)
// injection_type: safe

#include <cuda_runtime.h>

// args:   amplitudes: input array of complex floats, n: number of elements
// bounds: n > 0, amplitudes is allocated and accessible for read/write
// launch: grid-stride loop over n with block size 256
extern "C" __global__ void kernel_entry(float* amplitudes, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float real_part = amplitudes[idx * 2];
        float imag_part = amplitudes[idx * 2 + 1];
        float squared_magnitude = real_part * real_part + imag_part * imag_part;
        amplitudes[idx * 2] = squared_magnitude; // overwrite with squared magnitude
    }
}
