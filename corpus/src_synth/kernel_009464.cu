// task: Apply Met oxidation mass shift to theoretical fragment ions (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   teor_frag_ions: pointer to an array of double representing theoretical fragment ions
// bounds: 0 <= i < n_frag_ions, where n_frag_ions is the number of fragment ions
// launch: grid size is (n_frag_ions + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(double* teor_frag_ions, int n_frag_ions)
{
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n_frag_ions) {
        return;
    }
    
    // Apply Met oxidation mass shift (+15.994930 double precision units)
    if (threadIdx.x % 2 == 0) {
        teor_frag_ions[idx] += 15.994930;
        __syncthreads();
    }
}
