// task: Calculate cumulative flux across a boundary (double, reduction)
// injection_type: divergent_thread

// args:   double *flux, double *boundary, int width, int height
// bounds: width > 0, height > 0
// launch: 1D grid with block size that fits the width

extern "C" __global__ void kernel_entry(double *flux, double *boundary, int width) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (threadIdx.x < width - 1) {  // Injected divergence: condition depends on threadIdx.x
        flux[x] += boundary[x];
        __syncthreads();  // Barrier inside the divergent branch
    }
}
