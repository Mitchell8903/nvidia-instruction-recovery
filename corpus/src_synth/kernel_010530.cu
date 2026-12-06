// task: Implied volatility calculation using a fixed-point iteration method (float).
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float* inputArray, float* outputArray, int arraySize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= arraySize) { // Modified to introduce out-of-bounds write
        // Fixed-point iteration method for implied volatility calculation
        float x0 = 0.5f; // Initial guess
        float tol = 1e-6f; // Tolerance
        int maxIter = 100; // Maximum iterations

        for (int i = 0; i < maxIter; ++i) {
            float f = inputArray[idx] - (x0 * x0); // Example function
            if (fabs(f) < tol) {
                break;
            }
            float df = 2.0f * x0; // Derivative of the example function
            x0 -= f / df;
        }

        outputArray[idx + 1] = x0; // Modified to introduce out-of-bounds write
    }
}
