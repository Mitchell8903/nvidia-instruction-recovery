// task: Score matrix calculation using texture memory for scoring matrix (int, BLOSUM62)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x [query sequence], y [database sequence], scores [output score matrix], width [width of sequences], height [height of sequences]
// bounds: 0 <= x[i] < 26 for all i, 0 <= y[j] < 26 for all j
// launch: grid stride loop, bounds checked

__constant__ int blosum62[26][26];

extern "C" __global__ void kernel_entry(const char *x, const char *y, int *scores, int width, int height) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < height && j < width) {
        scores[i * width + j] = blosum62[x[i] - 'A'][y[j] - 'A'];
    }
}
