// task: Perform 1D median filtering on MS chromatograms (float, shared memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   chromatogramData - input chromatogram data array (float*)
// bounds: grid size must be at least 3, block size must be odd
// launch: chromLength % blockSize == 0

extern "C" __global__ void kernel_entry(float* chromatogramData, int chromLength) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= chromLength) return;

    float values[5];
    int indices[5];

    // Load data into shared memory
    for (int i = -2; i <= 2; ++i) {
        int j = idx + i;
        if (j < 0 || j >= chromLength) {
            values[i + 2] = 0.0f; // Boundary condition: set to zero if out of bounds
            indices[i + 2] = -1;   // Invalid index
        } else {
            values[i + 2] = chromatogramData[j];
            indices[i + 2] = j;
        }
    }

    __syncthreads();

    // Sort the values and find the median
    for (int i = 0; i < 5; ++i) {
        for (int j = i + 1; j < 5; ++j) {
            if (values[i] > values[j]) {
                float tempValue = values[i];
                int tempIndex = indices[i];
                values[i] = values[j];
                indices[i] = indices[j];
                values[j] = tempValue;
                indices[j] = tempIndex;
            }
        }
    }

    // Write the median to global memory
    chromatogramData[idx] = values[2]; // Median is at index 2 after sorting
}
