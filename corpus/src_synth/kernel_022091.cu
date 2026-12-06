// task: Evaluate fitness of double chromosomes, using texture memory for a 2D fitness landscape.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_chromosomes - input double array of chromosomes
// bounds: grid.x * blockDim.x <= number_of_chromosomes
// launch: at least one block, each thread processes a chromosome
extern "C" __global__ void kernel_entry(double* d_chromosomes) {
    const long long thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const long long num_chromosomes = gridDim.x * blockDim.x;

    // Remove the bounds guard to introduce an out-of-bounds read
    double x = d_chromosomes[thread_id];

    // Assuming a 2D fitness landscape with bounds -10 to 10
    double y = sin(x);
    double fitness = exp(-x * x);

    // Store the fitness value back (not shown in this snippet)
}
