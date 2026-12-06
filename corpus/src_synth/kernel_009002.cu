// task: Calculate base quality score distribution from a batch of reads (int, histogram, atomic)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   reads - input array of int representing base qualities; nreads - number of reads; bins - output array for histogram; nbins - size of bins array
// bounds: reads[i] is in the range [0, nbins)
// launch: 1D grid-stride loop; each thread processes one read

__device__ void atomic_add(int* val, int inc) {
    atomicAdd(val, inc);
}

extern "C" __global__ void kernel_entry(const int* reads, int nreads, int* bins, int nbins) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < static_cast<long long>(nreads)) {
        int read_val = reads[idx];
        atomic_add(&bins[read_val], 1);
    }
}
