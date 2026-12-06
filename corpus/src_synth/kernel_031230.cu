// task: Restrict pressure to coarser grid (double, volume averaging)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pressure: double*, in: input pressure field, size: long long, stride: long long
// bounds: size > 0, stride >= size
// launch: gridDim.x * blockDim.x == size

extern "C" __global__ void kernel_entry(double* pressure, const double* in, long long size, long long stride) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        double sum = 0.0;
        int count = 0;

        for (long long i = -1; i <= 1; ++i) {
            long long j = idx + i;
            if (j >= 0 && j < size) {
                sum += in[j * stride];
                count++;
            }
        }

        pressure[idx] = sum / count; // Removed atomicAdd to introduce WAW race
    }
}
