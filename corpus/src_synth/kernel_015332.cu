// task: Apply `double` divergence-free constraint to magnetic field using projection method.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   b0: input magnetic field (3D double array)
// bounds: 3D grid size must be at least 2 in each dimension
// launch: at least 1 block per 8x8x8 grid, shared memory is not used

extern "C" __global__ void kernel_entry(double* b0) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= 1 && x < gridDim.x * blockDim.x - 1 &&
        y >= 1 && y < gridDim.y * blockDim.y - 1 &&
        z >= 1 && z < gridDim.z * blockDim.z - 1) {
        
        double div = 
            (b0[(z+1)*3*gridDim.x*gridDim.y + y*3*gridDim.x + x] - b0[(z-1)*3*gridDim.x*gridDim.y + y*3*gridDim.x + x]) / (2 * gridDim.x) +
            (b0[z*3*gridDim.x*gridDim.y + (y+1)*3*gridDim.x + x] - b0[z*3*gridDim.x*gridDim.y + (y-1)*3*gridDim.x + x]) / (2 * gridDim.y) +
            (b0[z*3*gridDim.x*gridDim.y + y*3*gridDim.x + (x+1)] - b0[z*3*gridDim.x*gridDim.y + y*3*gridDim.x + (x-1)]) / (2 * gridDim.z);

        for (int i = 0; i < 3; ++i) {
            double Bnew = 
                b0[z*3*gridDim.x*gridDim.y + y*3*gridDim.x + x] - div * (b0[z*3*gridDim.x*gridDim.y + y*3*gridDim.x + x] / b0[(z+1)*3*gridDim.x*gridDim.y + y*3*gridDim.x + x]);
            b0[z*3*gridDim.x*gridDim.y + y*3*gridDim.x + x] = Bnew;
        }
    }
}
