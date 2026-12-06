// task: Deposit `float` cosmic ray energy into `double` gas cells using `atomicAdd`.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   crEnergy (input float array of cosmic ray energies), 
//         cellEnergy (output double array to accumulate energy in gas cells)
// bounds: crEnergy and cellEnergy are large enough for all indices, 0 <= idx < N
// launch: N threads, 1 block

__device__ void atomicAddDouble(double* addr, double value) {
    unsigned long long old, assumed;
    do {
        old = *reinterpret_cast<unsigned long long*>(addr);
        assumed = old;
    } while (__int_as_float(old) != __int_as_float(value + __uint_as_float(assumed)));
}

extern "C" __global__ void kernel_entry(const float* crEnergy, double* cellEnergy, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx % 2 == 0) { // Introduce divergence by checking threadIdx.x
        atomicAddDouble(&cellEnergy[idx], static_cast<double>(crEnergy[idx]));
    }
}
