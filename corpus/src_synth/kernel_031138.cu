// task: Compute semblance for a single NMO velocity, double precision
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input seismic data, size: number of samples in data, velocity: NMO velocity to apply
// bounds: 0 <= i < size for data access
// launch: grid-stride loop over all samples with block size equal to or greater than 256

__device__ double nmo(double time1, double time2, double velocity) {
    return sqrt(time1 * time1 + (time2 - velocity * time1) * (time2 - velocity * time1));
}

extern "C" __global__ void kernel_entry(double* data, int size, double velocity) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < size) {
        double nmo_time = nmo(data[i], data[i + 1], velocity);
        data[i] = nmo_time * nmo_time; // WAW race here
        data[i] = nmo_time * nmo_time; // Introduce a second write to the same address
    }
}
