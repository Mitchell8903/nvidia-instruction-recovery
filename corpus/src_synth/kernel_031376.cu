// task: Update saturation based on polymer flood model (float, concentration-dependent mobility)
// injection_type: safe

#include <cuda_runtime.h>

// args:   c_in: input concentration float*, out: output saturation float*, n: number of elements int
// bounds: n > 0
// launch: min(gridDim.x*blockDim.x, (n+255)/256) blocks, at least 256 threads per block

__device__ float mobility(float c) {
    // Example mobility function: linearly decreasing from 1 at c=0 to 0.5 at c=1
    return 1.0f - c * 0.5f;
}

extern "C" __global__ void kernel_entry(float* __restrict__ c_in, float* __restrict__ out, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        float conc = c_in[idx];
        float mob = mobility(conc);
        out[idx] = fminf(1.0f, fmaxf(0.0f, out[idx] + mob)); // Update saturation with bounds checking
    }
}
