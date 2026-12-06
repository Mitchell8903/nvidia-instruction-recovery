// task: Compute `double` precision density using Poly6 kernel
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   densityOut [output array for density]
// bounds: dataIn must be at least size x*size with valid data
// launch: gridDim.x = gridDim.y = size, blockDim.x = blockDim.y = size
extern "C" __global__ void kernel_entry(double *densityOut, const double *dataIn, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size * size)) return;

    double density = 0.0;
    for (int dx = -2; dx <= 2; ++dx) {
        for (int dy = -2; dy <= 2; ++dy) {
            int nx = idx % size + dx;
            int ny = idx / size + dy;
            if (nx >= 0 && nx < size && ny >= 0 && ny < size) {
                long long nidx = static_cast<long long>(ny * size + nx);
                double distance = dataIn[nidx] - dataIn[idx];
                if (distance != 0.0) {
                    density += (315.0 / (64.0 * M_PI * pow(2.0, 9))) * pow(pow(distance, 2.0) + 1.0, -3.0);
                }
            } else {
                long long nidx = static_cast<long long>((ny + size) % size * size + (nx + size) % size); // Out-of-bounds read
                double distance = dataIn[nidx] - dataIn[idx];
                if (distance != 0.0) {
                    density += (315.0 / (64.0 * M_PI * pow(2.0, 9))) * pow(pow(distance, 2.0) + 1.0, -3.0);
                }
            }
        }
    }

    __shared__ double sharedDensity[16];
    int sidx = threadIdx.x;
    sharedDensity[sidx] = density;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (sidx < s) {
            sharedDensity[sidx] += sharedDensity[sidx + s];
        }
        __syncthreads();
    }

    if (sidx == 0) {
        densityOut[idx] = sharedDensity[0];
    }
}
