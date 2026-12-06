// task: Perform two point crossover on int chromosomes.
// injection_type: divergent_thread

// args:   a: Parent 1 chromosome, b: Parent 2 chromosome, c: Child chromosome
// bounds: none (indices must be checked)
// launch: grid-stride loop over indices

#include <cuda_runtime.h>

__device__ void two_point_crossover(int *a, int *b, int *c, int size, int i) {
    if (i < 0 || i >= size) return;

    int point1 = i % size;
    int point2 = (i + size / 4) % size;

    if (point1 > point2) {
        int temp = point1;
        point1 = point2;
        point2 = temp;
    }

    for (int j = 0; j < size; ++j) {
        if (j >= point1 && j <= point2) {
            c[j] = a[j];
        } else {
            c[j] = b[j];
        }
    }
}

extern "C" __global__ void kernel_entry(int *a, int *b, int *c, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) two_point_crossover(a, b, c, size, i);
}
