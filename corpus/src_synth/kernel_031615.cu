// task: Bus fault impedance calculation (Z_fault_bus = Z_bus_ii + Z_ext, cdouble)
// injection_type: waw_data_race

#include <cuda_runtime.h>

typedef double2 cdouble;

__device__ cdouble add_cdouble(cdouble a, cdouble b) {
    return make_double2(a.x + b.x, a.y + b.y);
}

extern "C" __global__ void kernel_entry(cdouble *Z_bus_ii, cdouble *Z_ext, cdouble *Z_fault_bus, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        Z_fault_bus[idx] = add_cdouble(Z_bus_ii[idx], Z_ext[idx]);
    }
}
