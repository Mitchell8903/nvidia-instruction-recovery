// task: Update system box dimensions for NPT ensemble (double).
// injection_type: safe

#include <cuda_runtime.h>

// args:   dx, dy, dz - changes to box dimensions (double)
// bounds: none
// launch: grid stride loop
extern "C" __global__ void kernel_entry(double *dx, double *dy, double *dz) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < 3) {
        dx[i] += i == 0 ? 1.0 : (i == 1 ? 2.0 : 3.0);
        dy[i] += i == 0 ? 4.0 : (i == 1 ? 5.0 : 6.0);
        dz[i] += i == 0 ? 7.0 : (i == 1 ? 8.0 : 9.0);
    }
}
