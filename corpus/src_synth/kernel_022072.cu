// task: Evaluate Ackley function fitness for double chromosomes.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_chromosomes - input double array of chromosomes
// bounds: chrom_len is positive, d_chromosomes points to valid memory
// launch: 1 block per chromosome, 1 thread per element in the chromosome

__device__ double ackley(double x, double y) {
    const double a = 20.0;
    const double b = 0.2;
    const double c = 2.0 * M_PI;

    return -a * exp(-b * sqrt(0.5 * (x*x + y*y))) -
           exp(0.5 * (cos(c*x) + cos(c*y))) +
           a + exp(1.0);
}

extern "C" __global__ void kernel_entry(double* d_chromosomes, double* d_fitness, int chrom_len) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < chrom_len * 2) { // Each chromosome has 2 elements
        double x = d_chromosomes[idx];
        double y = d_chromosomes[idx + chrom_len];
        d_fitness[idx / 2] = ackley(x, y);
        d_fitness[idx / 2 + 1] = d_fitness[idx / 2]; // Out-of-bounds write
    }
}
