// task: Perform a 3D multigrid restriction for a double precision scalar (full weighting)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_out: output array, d_in: input array, nx, ny, nz: grid dimensions
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz; must be multiples of 2 for even reduction
// launch: (nx/2+1)*(ny/2+1)*(nz/2+1), (2,2,2)
extern "C" __global__ void kernel_entry(double *d_out, const double *d_in, int nx, int ny, int nz) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;
    long long k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i < nx / 2 + 1 && j < ny / 2 + 1 && k < nz / 2 + 1) {
        double sum = 0.0;
        int count = 0;

        for (int ii = -1; ii <= 1; ++ii) {
            for (int jj = -1; jj <= 1; ++jj) {
                for (int kk = -1; kk <= 1; ++kk) {
                    long long ni = i * 2 + ii;
                    long long nj = j * 2 + jj;
                    long long nk = k * 2 + kk;

                    if (ni >= 0 && ni < nx && nj >= 0 && nj < ny && nk >= 0 && nk < nz) {
                        sum += d_in[ni * (long long)ny * (long long)nz + nj * (long long)nz + nk];
                        count++;
                    }
                }
            }
        }

        if (count > 0) {
            if (threadIdx.x % 2 == 0) __syncthreads();
            d_out[i * (long long)ny / 2 * (long long)nz / 2 + j * (long long)nz / 2 + k] = sum / double(count);
        } else {
            if (threadIdx.x % 2 == 0) __syncthreads();
            d_out[i * (long long)ny / 2 * (long long)nz / 2 + j * (long long)nz / 2 + k] = 0.0;
        }
    }
}
