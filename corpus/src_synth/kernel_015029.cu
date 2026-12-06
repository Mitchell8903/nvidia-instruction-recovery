// task: Apply stout smearing to lattice gauge links (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   lattice: input gauge link field (double)
// bounds: lattice dimensions are power of 2, grid stride loops used
// launch: gridDim.x * blockDim.x must equal lattice size

__device__ double stout_smear(double lattice, int dim) {
    return (lattice + __shfl_xor_sync(0xFFFFFFFF, lattice, dim)) / 2.0;
}

extern "C" __global__ void kernel_entry(double* gauge_links, long long lattice_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lattice_size) return;

    double link = gauge_links[idx];
    gauge_links[idx] = stout_smear(link, 1); // Original line

    // Inject out-of-bounds read
    double oob_value = gauge_links[idx + 1]; // Shifted by +1
}
