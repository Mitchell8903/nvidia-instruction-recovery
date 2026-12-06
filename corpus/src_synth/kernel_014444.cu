// task: 2D lifting scheme DWT update step (Db2.2, float, column-wise)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input array, output: output array, N: size of the array
// bounds: 0 <= i < N
// launch: (N/256, 1, 1)

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2)
        return;

    const long long i = static_cast<long long>(idx);

    // Load data
    float x0 = input[i * 2];
    float x1 = input[i * 2 + 1];

    // Compute update step
    float y0 = (x0 + x1) / 2.0f;
    float y1 = (x0 - x1) / 2.0f;

    // Store results
    output[i * 2] = y0; // OUT-OF-BOUNDS WRITE
    output[i * 2 + 1] = y1;
}
