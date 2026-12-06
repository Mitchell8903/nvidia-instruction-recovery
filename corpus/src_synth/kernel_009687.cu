// task: Perform parallel dynamic programming for sequence alignment with affine gap penalty (float, banded)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a: input sequence 1, b: input sequence 2, len1: length of sequence 1, len2: length of sequence 2, gap_open: affine gap open penalty, gap_extend: affine gap extend penalty, band_width: width of the banded alignment
// bounds: len1 and len2 are positive integers, a and b are arrays of at least len1 and len2 elements respectively
// launch: 1D block, 1D grid where each thread computes one cell in the banded DP matrix

__device__ float min3(float a, float b, float c) {
    return fminf(a, fminf(b, c));
}

extern "C" __global__ void kernel_entry(const char* a, const char* b, int len1, int len2, float gap_open, float gap_extend, int band_width, float* dp_matrix) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check for the grid
    if (i >= len1 || j >= len2) return;

    // Band bounds check
    int band_start = max(0, j - band_width);
    int band_end = min(len1, j + band_width + 1);
    if (i < band_start || i >= band_end) return;

    float match = a[i] == b[j] ? 2.0f : -1.0f;
    float x_value = max(dp_matrix[(i-1)*len2 + j] + gap_extend, dp_matrix[(i-1)*len2 + (j-1)] + gap_open);
    float y_value = max(dp_matrix[i*len2 + (j-1)] + gap_extend, dp_matrix[(i-1)*len2 + (j-1)] + gap_open);
    float d_value = dp_matrix[(i-1)*len2 + (j-1)] + match;

    dp_matrix[i*len2 + j] = min3(x_value, y_value, d_value);

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
