// task: Apply reflecting boundary conditions (double) to specific dimensions only.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input - pointer to input data, dimX - width of input grid, dimY - height of input grid, dimZ - depth of input grid, reflectX - whether to reflect in X, reflectY - whether to reflect in Y, reflectZ - whether to reflect in Z
// bounds: dimX > 0, dimY > 0, dimZ > 0
// launch: grid stride loop over dimensions, no shared memory

extern "C" __global__ void kernel_entry(double* input, int dimX, int dimY, int dimZ, bool reflectX, bool reflectY, bool reflectZ) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < dimX && y < dimY && z < dimZ) {
        double* ptr = input + z * dimX * dimY + y * dimX + x;

        if (reflectX && x > 0 && x < dimX - 1) {
            long long reflect_x = (dimX - 2 - x);
            ptr[0] = ptr[-1];
            ptr[reflect_x] = ptr[x];
        } else if (reflectX) {
            ptr[0] = ptr[-1];
        }

        if (reflectY && y > 0 && y < dimY - 1) {
            long long reflect_y = (dimY - 2 - y);
            ptr[0] = ptr[-dimX];
            ptr[reflect_y * dimX + x] = ptr[y * dimX + x];
        } else if (reflectY) {
            ptr[0] = ptr[-dimX];
        }

        if (reflectZ && z > 0 && z < dimZ - 1) {
            long long reflect_z = (dimZ - 2 - z);
            ptr[0] = ptr[-dimX * dimY];
            ptr[reflect_z * dimX * dimY + y * dimX + x] = ptr[z * dimX * dimY + y * dimX + x];
        } else if (reflectZ) {
            ptr[0] = ptr[-dimX * dimY];
        }

        // Injected barrier divergence
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
    }
}
