// task: Uniform mutation on float genes, clamping values to a predefined range.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data (float*): Pointer to gene data array
//         mutations (char*): Pointer to mutation array
//         bounds_min (float): Minimum value for clamping
//         bounds_max (float): Maximum value for clamping
// launch: Each block processes a subset of the genes

extern "C" __global__ void kernel_entry(float* data, char* mutations, float bounds_min, float bounds_max) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= *reinterpret_cast<int*>(mutations)) return;

    float gene = data[idx];
    float mutation = *reinterpret_cast<float*>(&mutations[4]);
    float new_gene = gene * mutation;

    if (new_gene < bounds_min) new_gene = bounds_min;
    if (new_gene > bounds_max) new_gene = bounds_max;

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    data[idx] = new_gene;
}
