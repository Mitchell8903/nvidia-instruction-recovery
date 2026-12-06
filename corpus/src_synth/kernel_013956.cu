// task: Float 1D Fractional Delay Filter (Lagrange interpolation)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: float* - Input array
//         output: float* - Output array
//         delay: float - Delay value in samples
//         length: int - Length of the input and output arrays
// bounds: input and output arrays must be at least 'length' elements long
// launch: grid size: (1, 1), block size: (length)
extern "C" __global__ void kernel_entry(float* input, float* output, float delay, int length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < length) {
        long long offset = static_cast<long long>(delay);
        float fractionalPart = delay - offset;
        float result = 0.0f;

        for (int i = -2; i <= 2; ++i) {
            int j = idx + static_cast<int>(offset + i);
            if (j >= 0 && j < length) {
                float weight = fractionalPart * fractionalPart;
                weight *= (fractionalPart - 1.0f);
                weight *= (fractionalPart - 2.0f);

                result += input[j] * weight;
            }
        }

        output[idx] = result;
    }
}
