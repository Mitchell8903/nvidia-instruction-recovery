// task: Compute center of mass for a molecule (double precision reduction).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos_ptr - pointer to position data (3D double)
// bounds: N is number of atoms, must be positive
// launch: 1 block, grid size N, no shared memory

extern "C" __global__ void kernel_entry(double* pos_ptr, double* com_ptr, int N) {
    const long long idx = blockIdx.x;
    
    if (idx >= N) return;
    
    const double* pos = pos_ptr + 3 * idx;
    double x = pos[0];
    double y = pos[1];
    double z = pos[2];
    
    com_ptr[idx] = x; // WAW data race: multiple threads write to the same memory address without coordination
}
