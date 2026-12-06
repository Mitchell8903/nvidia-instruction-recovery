// task: Apply a Wiener filter for noise reduction in MS spectra (float, FFT-based)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: complex float spectrum, output: filtered spectrum, filterCoefficients: real float coefficients, n: length of the spectra
// bounds: n is a power of 2
// launch: grid stride loop, block size must be at least n/32 to ensure full coverage

__device__ void wienerFilter(float xRe, float xIm, float hRe, float hIm, float *outputRe, float *outputIm) {
    // Compute the Wiener filter
    float numReal = xRe * hRe + xIm * hIm;
    float numImag = xRe * hIm - xIm * hRe;
    float den = (hRe * hRe + hIm * hIm);
    if (den == 0.0f) {
        outputRe[0] = 0.0f;
        outputIm[0] = 0.0f;
    } else {
        outputRe[0] = numReal / den;
        outputIm[0] = numImag / den;
    }
}

extern "C" __global__ void kernel_entry(float *input, float *output, const float *filterCoefficients, int n) {
    // Calculate the global index
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx >= n / 2) return; // Only process the first half of the spectrum

    // Load data
    float xRe = input[idx * 2];
    float xIm = input[idx * 2 + 1];
    float hRe = filterCoefficients[idx];
    float hIm = filterCoefficients[n - idx];

    // Apply Wiener filter
    float outputRe;
    float outputIm;
    wienerFilter(xRe, xIm, hRe, hIm, &outputRe, &outputIm);

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // Store result
    output[idx * 2] = outputRe;
    output[idx * 2 + 1] = outputIm;
}
