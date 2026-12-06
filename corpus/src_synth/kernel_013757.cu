// task: Ultrasound harmonic imaging, float, second harmonic component extraction
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: input ultrasound data, float*; N: size of the input data, int
// bounds: 0 <= i < N
// launch: grid-stride loop over all elements in data

extern "C" __global__ void kernel_entry(float* data, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float value = data[i];
    float second_harmonic = value * value; // Simple quadratic transformation for harmonic extraction

    data[i] = second_harmonic; // Vulnerability: out-of-bounds write
}
